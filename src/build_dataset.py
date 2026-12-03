"""Turn the player-level VLR.gg export into one row per team per map.

Usage:
    python src/build_dataset.py path/to/VCTdata.csv data/maps.parquet

Each output row describes one team's result on one map, plus the round-level
stats that later become features (pistols, full-buy rounds, first kills).
Nothing here looks across matches, so nothing here can leak the future.
"""
import json
import sys

import numpy as np
import pandas as pd


def parse_economy(raw):
    """Return list of (buy_type, won) per round, or None if missing."""
    if not isinstance(raw, str) or not raw.startswith("["):
        return None
    try:
        return [(r.get("buy_type"), bool(r.get("won"))) for r in json.loads(raw)]
    except (ValueError, TypeError):
        return None


def pistol_stats(seq):
    """Pistol rounds are round 1 and round 13 (first round of each half)."""
    if not isinstance(seq, str):
        return 0, 0
    rounds = seq.split()
    won, played = 0, 0
    for idx in (0, 12):
        if idx < len(rounds):
            played += 1
            won += rounds[idx] == "W"
    return won, played


def is_international(tournament):
    if "LOCK//IN" in tournament or "Masters" in tournament:
        return 1
    return int(tournament.startswith("Valorant Champions"))


def main(src, dst):
    df = pd.read_csv(src, low_memory=False)
    df["date"] = pd.to_datetime(df["match_date"], format="%m/%d/%Y")

    # Map order inside a match: the order rows first appear in the export.
    first_id = df.groupby(["match_id", "map"])["id"].min().rename("first_row_id")
    df = df.merge(first_id, on=["match_id", "map"])

    team_rows = []
    for (match_id, map_name, team), g in df.groupby(["match_id", "map", "team"], sort=False):
        head = g.iloc[0]
        pw, pp = pistol_stats(head["round_sequence"])
        team_rows.append({
            "match_id": match_id,
            "map": map_name,
            "team": team,
            "date": head["date"],
            "tournament": head["tournament"],
            "stage": head["stage"],
            "first_row_id": head["first_row_id"],
            "won": int(head["result"] == "Win"),
            "rounds_won": int(head["rounds_won"]),
            "rounds_lost": int(head["rounds_lost"]),
            "pistol_won": pw,
            "pistol_played": pp,
            "first_kills": g["first_kills"].fillna(0).sum(),
            "first_deaths": g["first_deaths"].fillna(0).sum(),
            "avg_rating": g["vlr_rating"].mean(),
            "players": "|".join(sorted(g["player"].astype(str))),
            "player_ratings": json.dumps(dict(zip(g["player"].astype(str), g["vlr_rating"].astype(float)))),
            "economy": head["round_economy"],
        })
    maps = pd.DataFrame(team_rows)

    # Full-buy rounds need both teams' buy type for the same round.
    maps["econ"] = maps["economy"].map(parse_economy)
    opp = maps[["match_id", "map", "team", "econ"]].rename(columns={"team": "opp", "econ": "opp_econ"})
    maps = maps.merge(opp, on=["match_id", "map"])
    maps = maps[maps["team"] != maps["opp"]].copy()

    fb_won, fb_played = [], []
    for mine, theirs in zip(maps["econ"], maps["opp_econ"]):
        if mine is None or theirs is None or len(mine) != len(theirs):
            fb_won.append(np.nan)
            fb_played.append(np.nan)
            continue
        both_full = [(m[1]) for m, t in zip(mine, theirs) if m[0] == "$$$" and t[0] == "$$$"]
        fb_won.append(sum(both_full))
        fb_played.append(len(both_full))
    maps["fullbuy_won"] = fb_won
    maps["fullbuy_played"] = fb_played
    maps["international"] = maps["tournament"].map(is_international)
    maps = maps.drop(columns=["economy", "econ", "opp_econ"])

    # Series result: who won more maps in the match.
    maps_won = maps.groupby(["match_id", "team"])["won"].sum().rename("maps_won_in_series")
    maps = maps.merge(maps_won, on=["match_id", "team"])
    maps = maps.sort_values(["date", "match_id", "first_row_id", "team"]).reset_index(drop=True)
    maps.to_parquet(dst, index=False)
    print(f"wrote {len(maps)} team-map rows ({maps[['match_id', 'map']].drop_duplicates().shape[0]} maps) to {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
