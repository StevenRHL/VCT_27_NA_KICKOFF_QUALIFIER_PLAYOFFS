"""Agents: what each player plays, how well, and on which maps (VLR player match history).

Usage:
    import agents
    roster = agents.roster(match_html)                       # {team tag: [(name, vlr id, slug)]}
    games = agents.history(roster, since, until)            # one row per player per map played
    agents.top_agents(games)

Source: vlr.gg/player/matches/<id>/<slug>/?page=N lists every map a player played with their agent, the
score and their rating, so one or two pages per player cover a year. Pages are fetched fresh each run,
since new matches push old ones onto later pages.
"""
import re

import pandas as pd
from bs4 import BeautifulSoup

from scrape_vlr import fetch, text

MAX_PAGES = 15   # only fetched until a page goes past the start of the window


def roster(match_html):
    """Both teams' players from a VLR match page (works before the match is played)."""
    soup = BeautifulSoup(match_html, "html.parser")
    out = {}
    for a in soup.select('.vm-stats-game a[href^="/player/"]'):
        _, _, pid, slug = a["href"].split("/")[:4]
        name = text(a.select_one(".ovw-player-name"))
        team = text(a.select_one(".ovw-player-tag"))
        if name and (name, pid, slug) not in out.setdefault(team, []):
            out[team].append((name, pid, slug))
    return out


def number(el):
    try:
        return float(text(el))
    except (TypeError, ValueError):
        return float("nan")


def player_games(name, pid, slug, since, until):
    """Every map the player played in [since, until): date, team, opponent, map, agent, result, stats."""
    rows, header = [], None
    for page in range(1, MAX_PAGES + 1):
        soup = BeautifulSoup(fetch(f"/player/matches/{pid}/{slug}/?page={page}", use_cache=False), "html.parser")
        cards = soup.select("a.wf-card")
        if not cards:
            break
        oldest = None
        for c in cards:
            classes = c.get("class", [])
            if "m-item" in classes:   # a match: date and the two teams (player's team first)
                found = re.search(r"(\d{4}/\d{2}/\d{2})", text(c))
                teams = [text(t) for t in c.select(".m-item-team-name")]
                header = {"date": pd.Timestamp(found.group(1).replace("/", "-")) if found else pd.NaT,
                          "team": teams[0] if teams else "", "opp": teams[1] if len(teams) > 1 else "",
                          "match": c["href"].split("/")[1]}
                oldest = header["date"]
            elif "m-item-games-item" in classes and header is not None:   # one map of that match
                if not (since <= header["date"] < until):
                    continue
                img = c.select_one(".m-item-games-comp-group img")
                score = re.findall(r"\d+", text(c.select_one(".score")))
                kda = [number(x) for x in c.select(".pg-stat .pg-v .pg-n")]
                result = c.select_one(".m-item-games-result")
                rows.append({
                    **header, "player": name,
                    "map": text(c.select_one(".map")),
                    "agent": (img.get("title") or img.get("alt", "")).title() if img else "",
                    "won": int("mod-win" in (result.get("class", []) if result else [])),
                    "rounds_won": int(score[0]) if len(score) == 2 else None,
                    "rounds_lost": int(score[1]) if len(score) == 2 else None,
                    "rating": number(c.select_one('.pg-stat[title^="Rating"] .pg-v')),
                    "kills": kda[0] if len(kda) == 3 else float("nan"),
                    "deaths": kda[1] if len(kda) == 3 else float("nan"),
                })
        if oldest is not None and oldest < since:
            break
    return rows


def history(team_rosters, since, until):
    rows = []
    for team, players in team_rosters.items():
        for name, pid, slug in players:
            for r in player_games(name, pid, slug, since, until):
                rows.append({**r, "roster": team})
    df = pd.DataFrame(rows)
    return df[df["agent"] != ""] if len(df) else df


def top_agents(games, n=3):
    """Each player's most-played agents: maps, share of their maps, rating, win rate."""
    g = (games.groupby(["roster", "player", "agent"])
              .agg(maps=("won", "size"), rating=("rating", "mean"), win_rate=("won", "mean")).reset_index())
    g["share"] = g["maps"] / g.groupby(["roster", "player"])["maps"].transform("sum")
    return (g.sort_values(["roster", "player", "maps"], ascending=[True, True, False])
             .groupby(["roster", "player"]).head(n))

