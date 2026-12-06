"""Scrape VLR.gg event pages into the same one-row-per-team-per-map table as build_dataset.py.

Usage:
    python src/scrape_vlr.py data/maps_vlr.parquet 3186:3 3179:2
        each argument is VLR_EVENT_ID:TIER  (1 = partnered, 2 = Challengers/qualifier playoffs, 3 = open qualifier)

Every page is cached in data/vlr_cache/, so re-running only downloads new or unfinished matches.
Requests are slow on purpose (one every 1.5 s) to be polite to VLR.
"""
import json
import pathlib
import re
import sys
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE = "https://www.vlr.gg"
CACHE = pathlib.Path(__file__).resolve().parent.parent / "data" / "vlr_cache"
HEADERS = {"User-Agent": "Mozilla/5.0 (valorant-predictions hobby project)"}
_last_request = [0.0]


def fetch(path, use_cache=True):
    """GET a VLR page with caching, pacing and retries."""
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / (re.sub(r"[^A-Za-z0-9]+", "_", path.strip("/")) + ".html")
    if use_cache and file.exists():
        return file.read_text()
    for attempt in range(5):
        wait = 1.5 - (time.time() - _last_request[0])
        if wait > 0:
            time.sleep(wait)
        _last_request[0] = time.time()
        try:
            r = requests.get(BASE + path, headers=HEADERS, timeout=45)
            if r.status_code == 200:
                file.write_text(r.text)
                return r.text
            print(f"  {path}: HTTP {r.status_code}, retrying")
        except requests.RequestException as e:
            print(f"  {path}: {type(e).__name__}, retrying")
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not fetch {path}")


def text(el):
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip() if el else ""


def event_matches(event_id):
    """Every match on an event's match list: id, teams, status, stage. Always fetched fresh."""
    soup = BeautifulSoup(fetch(f"/event/matches/{event_id}/?series_id=all", use_cache=False), "html.parser")
    out = []
    for a in soup.select("a.match-item"):
        mid = re.match(r"/(\d+)/", a["href"]).group(1)
        teams = [text(t) for t in a.select(".match-item-vs-team-name")]
        scores = [text(s) for s in a.select(".match-item-vs-team-score")]
        out.append({
            "score1": int(scores[0]) if len(scores) > 1 and scores[0].isdigit() else None,
            "score2": int(scores[1]) if len(scores) > 1 and scores[1].isdigit() else None,
            "match_id": int(mid),
            "href": a["href"],
            "team1": teams[0] if teams else "TBD",
            "team2": teams[1] if len(teams) > 1 else "TBD",
            "status": text(a.select_one(".ml-status")),
            "series": text(a.select_one(".match-item-event-series")),
            "stage": text(a.select_one(".match-item-event")),
        })
    return out


def match_best_of(html):
    soup = BeautifulSoup(html, "html.parser")
    notes = [text(n) for n in soup.select(".match-header-vs-note")]
    return next((int(n[2:]) for n in notes if re.fullmatch(r"Bo\d", n)), 3)


def parse_match(html, match_id, tournament, tier):
    """One row per team per map played in the match."""
    soup = BeautifulSoup(html, "html.parser")
    ts = soup.select_one(".match-header-date .moment-tz-convert")
    date = pd.Timestamp(ts["data-utc-ts"][:10]) if ts else pd.NaT
    notes = [text(n) for n in soup.select(".match-header-vs-note")]
    bo = next((int(n[2:]) for n in notes if re.fullmatch(r"Bo\d", n)), None)
    stage = text(soup.select_one(".match-header-event-series"))

    rows = []
    for order, game in enumerate(soup.select(".vm-stats-game")):
        if game.get("data-game-id") in (None, "all"):
            continue
        header = game.select_one(".vm-stats-game-header")
        if header is None:
            continue
        names = [text(t) for t in header.select(".team-name")]
        scores = [text(s) for s in header.select(".score")]
        map_name = text(header.select_one(".map-name")).replace("PICK", "").strip()
        if len(names) != 2 or len(scores) != 2 or not all(s.isdigit() for s in scores):
            continue  # map not played
        scores = [int(s) for s in scores]

        # round by round: which team won each round (for pistol rounds 1 and 13)
        round_winner = []
        for col in game.select(".vlr-rounds-row-col"):
            sq = col.select(".rnd-sq")
            if len(sq) == 2 and col.select_one(".rnd-num"):
                round_winner.append(0 if "mod-win" in sq[0]["class"] else 1 if "mod-win" in sq[1]["class"] else None)

        # player tables: first table = team 1, second = team 2
        tables = game.select(".ovw-table") or game.select("table.wf-table-inset")
        players = [[], []]
        for side, table in enumerate(tables[:2]):
            for row in table.select(".ovw-row:not(.mod-head)"):
                name = text(row.select_one(".ovw-player-name"))
                if not name:
                    continue

                def stat(col):
                    cell = row.select_one(f'[data-col="{col}"] .side.mod-both')
                    try:
                        return float(text(cell))
                    except ValueError:
                        return float("nan")
                players[side].append({"player": name, "rating": stat("rating2"),
                                      "fk": stat("fb"), "fd": stat("fd")})
        if len(tables) == 1:  # one combined table: split it 5 / 5
            allp = players[0]
            players = [allp[:5], allp[5:]]

        for side in (0, 1):
            pw = sum(1 for r in (0, 12) if r < len(round_winner) and round_winner[r] == side)
            pp = sum(1 for r in (0, 12) if r < len(round_winner) and round_winner[r] is not None)
            ps = players[side]
            rows.append({
                "match_id": match_id, "map": map_name, "team": names[side], "date": date,
                "tournament": tournament, "stage": stage, "first_row_id": order,
                "won": int(scores[side] > scores[1 - side]),
                "rounds_won": scores[side], "rounds_lost": scores[1 - side],
                "pistol_won": pw, "pistol_played": pp,
                "first_kills": sum(p["fk"] for p in ps if p["fk"] == p["fk"]),
                "first_deaths": sum(p["fd"] for p in ps if p["fd"] == p["fd"]),
                "avg_rating": pd.Series([p["rating"] for p in ps], dtype=float).mean(),
                "players": "|".join(sorted(p["player"] for p in ps)),
                "player_ratings": json.dumps({p["player"]: p["rating"] for p in ps}),
                "opp": names[1 - side],
                "fullbuy_won": float("nan"), "fullbuy_played": float("nan"),
                "international": 0, "tier": tier, "best_of": bo, "source": "vlr",
            })
    df = pd.DataFrame(rows)
    if len(df):
        df["maps_won_in_series"] = df.groupby("team")["won"].transform("sum")
    return df


def event_name(event_id):
    soup = BeautifulSoup(fetch(f"/event/matches/{event_id}/?series_id=all"), "html.parser")
    return text(soup.select_one("h1")) or f"VLR event {event_id}"


def scrape_event(event_id, tier):
    name = event_name(event_id)
    matches = event_matches(event_id)
    done = [m for m in matches if m["status"] == "Completed"]
    print(f"{name}: {len(done)} completed of {len(matches)} matches")
    frames = []
    for i, m in enumerate(done, 1):
        try:
            df = parse_match(fetch(m["href"]), m["match_id"], name, tier)
            if len(df) == 0 or (df["map"] == "TBD").any():   # cached while live: maps not named yet
                df = parse_match(fetch(m["href"], use_cache=False), m["match_id"], name, tier)
        except RuntimeError as e:
            print(f"  skip {m['match_id']}: {e}")
            continue
        frames.append(df)
        if i % 25 == 0:
            print(f"  {i}/{len(done)}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main(dst, specs):
    frames = []
    for spec in specs:
        event_id, tier = spec.split(":")
        frames.append(scrape_event(int(event_id), int(tier)))
    out = pd.concat(frames, ignore_index=True)
    out = out[out["players"].str.count(r"\|") == 4]  # keep maps with a full 5v5 box score
    out.to_parquet(dst, index=False)
    print(f"wrote {len(out)} team-map rows ({out[['match_id', 'map']].drop_duplicates().shape[0]} maps) to {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
