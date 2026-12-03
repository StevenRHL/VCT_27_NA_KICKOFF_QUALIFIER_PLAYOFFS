"""Pull VALORANT series from the GRID API into the same team-per-map table as build_dataset.py.

Usage:
    python src/fetch_grid.py data/maps_grid.parquet

Covers partnered VCT events (tier 1) and Americas Challengers (tier 2). GRID has no VLR rating,
so each player's raw per-map stats (kills, deaths, damage, rounds) are kept in `player_stats`
and merge_maps.py turns them into a VLR-rating stand-in.
Each series is cached in data/grid_cache/ so re-runs only fetch new series.
"""
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "grid_cache"
CENTRAL = "https://api-op.grid.gg/central-data/graphql"
SERIES_STATE = "https://api-op.grid.gg/live-data-feed/series-state/graphql"


def load_key():
    """GRID_API_KEY from the environment, or from a .env file in the project folder."""
    key = os.environ.get("GRID_API_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith("GRID_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit("No key found. Add GRID_API_KEY=... to a .env file in the project folder.")
    return key


def gql(url, query, key, variables=None):
    body = json.dumps({"query": query, "variables": variables or {}}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "x-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"errors": [{"message": f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"}]}
    except (urllib.error.URLError, TimeoutError) as e:
        return {"errors": [{"message": f"Could not reach GRID: {e}"}]}
VALORANT = 6
# (from, to, which tournaments) — tier 1 starts at Masters Santiago so it overlaps the VLR export
# (used to calibrate the rating stand-in), Challengers goes back further for tier-2 history.
WINDOWS = [("2025-01-01", "2026-12-31", "challengers"), ("2026-02-27", "2026-12-31", "tier1")]
AMERICAS_CHALLENGERS = re.compile(r"^Challengers (NA|BR|LATAM)", re.I)
TIER1 = re.compile(r"^(VCT (Americas|EMEA|Pacific|CN)|VALORANT Masters|Champions)", re.I)

LIST_Q = """query S($f: SeriesFilter, $after: Cursor) { allSeries(first: 50, after: $after, filter: $f,
    orderBy: StartTimeScheduled) { pageInfo { endCursor hasNextPage }
    edges { node { id startTimeScheduled tournament { name } } } } }"""
STATE_Q = """query { seriesState(id: "%s") { id format finished startedAt teams { name won score }
  games { sequenceNumber finished map { name } teams { name won score
      players { name kills deaths ... on GamePlayerStateValorant { damageDealt } } }
    segments { type sequenceNumber teams { name won firstKill } } } } }"""


def call(url, query, key, variables=None):
    for attempt in range(6):
        res = gql(url, query, key, variables)
        err = str(res.get("errors", ""))
        if not res.get("errors"):
            return res["data"]
        if "429" in err or "rate" in err.lower() or "Could not reach" in err:
            time.sleep(10 * (attempt + 1))
            continue
        raise RuntimeError(err[:300])
    raise RuntimeError("GRID kept rate-limiting, try again later")


def list_series(key):
    """Series list, cached for 6 hours (listing two years of VALORANT takes a few minutes)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / "_series_list.json"
    if file.exists() and time.time() - file.stat().st_mtime < 6 * 3600:
        return {k: tuple(v) for k, v in json.loads(file.read_text()).items()}
    found = _list_series(key)
    file.write_text(json.dumps(found))
    return found


def _list_series(key):
    found = {}
    for lo, hi, kind in WINDOWS:
        f = {"titleId": VALORANT, "startTimeScheduled": {"gte": lo + "T00:00:00Z", "lte": hi + "T23:59:59Z"}}
        after = None
        while True:
            d = call(CENTRAL, LIST_Q, key, {"f": f, "after": after})["allSeries"]
            for e in d["edges"]:
                n = e["node"]
                name = n["tournament"]["name"]
                if kind == "challengers" and AMERICAS_CHALLENGERS.search(name):
                    found[n["id"]] = (name, 2)
                elif kind == "tier1" and TIER1.search(name) and "Game Changers" not in name:
                    found[n["id"]] = (name, 1)
            if not d["pageInfo"]["hasNextPage"]:
                break
            after = d["pageInfo"]["endCursor"]
    return found


def series_state(sid, key):
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / f"{sid}.json"
    if file.exists():
        return json.loads(file.read_text())
    for attempt in range(2):
        data = call(SERIES_STATE, STATE_Q % sid, key) or {}
        if "seriesState" in data:
            break
        time.sleep(3)   # empty answer: GRID has no state for this series (often never played)
    else:
        raise RuntimeError(f"no series state returned: {str(data)[:200]}")
    s = data["seriesState"]
    if s and s.get("finished"):
        file.write_text(json.dumps(s))   # only cache finished series
    time.sleep(0.3)
    return s


def series_rows(s, tournament, tier):
    if not s or not s.get("finished"):
        return []
    bo = int(re.search(r"\d+", s.get("format") or "") .group()) if re.search(r"\d+", s.get("format") or "") else None
    date = pd.Timestamp(s["startedAt"][:10]) if s.get("startedAt") else pd.NaT
    stage = tournament.split("(", 1)[1].rstrip(")") if "(" in tournament else ""
    rows = []
    for g in s["games"] or []:
        if not g.get("finished") or len(g["teams"]) != 2 or not g.get("map"):
            continue
        rounds = [r for r in (g.get("segments") or []) if r.get("type") == "round"]
        n_rounds = len(rounds) or sum(t["score"] for t in g["teams"])
        for side in (0, 1):
            t, o = g["teams"][side], g["teams"][1 - side]
            mine = [next((x for x in r["teams"] if x["name"] == t["name"]), {}) for r in
                    sorted(rounds, key=lambda r: r["sequenceNumber"])]
            pistols = [mine[i] for i in (0, 12) if i < len(mine)]
            ps = t["players"]
            rows.append({
                "match_id": f"grid{s['id']}", "map": g["map"]["name"].title(), "team": t["name"],
                "date": date, "tournament": tournament.split(" (")[0], "stage": stage,
                "first_row_id": g["sequenceNumber"], "won": int(bool(t["won"])),
                "rounds_won": t["score"], "rounds_lost": o["score"],
                "pistol_won": sum(bool(p.get("won")) for p in pistols), "pistol_played": len(pistols),
                "first_kills": sum(bool(r.get("firstKill")) for r in mine),
                "first_deaths": sum(1 for r in mine if r and not r.get("firstKill")),
                "players": "|".join(sorted(p["name"] for p in ps)),
                "player_stats": json.dumps({p["name"]: [p["kills"], p["deaths"], p.get("damageDealt"), n_rounds]
                                            for p in ps}),
                "opp": o["name"], "fullbuy_won": float("nan"), "fullbuy_played": float("nan"),
                "international": int(bool(re.match(r"(VALORANT Masters|Champions)", tournament))),
                "tier": tier, "best_of": bo, "source": "grid",
            })
    df = pd.DataFrame(rows)
    if len(df):
        df["maps_won_in_series"] = df.groupby("team")["won"].transform("sum")
    return df.to_dict("records")


def main(dst):
    key = load_key()
    series = list_series(key)
    print(f"{len(series)} series to load ({sum(v[1] == 1 for v in series.values())} tier 1)")
    rows = []
    for i, (sid, (tournament, tier)) in enumerate(sorted(series.items()), 1):
        try:
            rows += series_rows(series_state(sid, key), tournament, tier)
        except RuntimeError as e:
            print(f"  skip {sid}: {e}")
        if i % 100 == 0:
            print(f"  {i}/{len(series)}")
    out = pd.DataFrame(rows)
    out = out[out["players"].str.count(r"\|") == 4]
    out.to_parquet(dst, index=False)
    print(f"wrote {len(out)} team-map rows ({out[['match_id', 'map']].drop_duplicates().shape[0]} maps) to {dst}")


if __name__ == "__main__":
    main(sys.argv[1])
