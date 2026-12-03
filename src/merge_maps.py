"""Combine the three data sources into one team-per-map table for features.py.

Usage:
    python src/merge_maps.py data/maps_all.parquet

Sources:
    data/maps.parquet       VLR export, partnered events to Masters Santiago 2026 (tier 1)
    data/maps_grid.parquet  GRID: VCT 2026 after Santiago + Americas Challengers (no VLR rating)
    data/maps_vlr.parquet   VLR scrape: VCT 2027 NA open qualifier + qualifier playoffs

GRID has no VLR rating, so a stand-in is fitted on Masters Santiago, which both sources cover:
    rating ~ kills/round + deaths/round + damage/round   (linear regression on matched players)
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

EXPORT_END = pd.Timestamp("2026-03-15")
COLUMNS = ["match_id", "map", "team", "date", "tournament", "stage", "first_row_id", "won", "rounds_won",
           "rounds_lost", "pistol_won", "pistol_played", "first_kills", "first_deaths", "avg_rating", "players",
           "player_ratings", "opp", "fullbuy_won", "fullbuy_played", "international", "maps_won_in_series",
           "tier", "best_of", "source"]


def per_round(stats):
    k, d, dmg, n = stats
    n = max(n or 1, 1)
    return [k / n, d / n, (dmg if dmg is not None else np.nan) / n]


def fit_rating_proxy(export, grid):
    """Match the same player on the same map of Masters Santiago in both sources."""
    e = export[export["tournament"] == "Valorant Masters Santiago 2026"]
    g = grid[(grid["date"] >= "2026-02-27") & (grid["date"] <= EXPORT_END)]
    vlr = {}
    for r in e.itertuples():
        for p, rt in json.loads(r.player_ratings).items():
            vlr[(r.map, r.date, p.lower())] = rt
    X, y = [], []
    for r in g.itertuples():
        for p, st in json.loads(r.player_stats).items():
            for shift in (0, -1, 1):  # GRID uses UTC start time, VLR the local date
                key = (r.map, r.date + pd.Timedelta(days=shift), p.lower())
                if key in vlr and vlr[key] == vlr[key]:
                    X.append(per_round(st))
                    y.append(vlr[key])
                    break
    X, y = np.array(X, dtype=float), np.array(y)
    ok = ~np.isnan(X).any(axis=1)
    if ok.sum() < 50:
        print(f"  only {ok.sum()} matched players, using a fixed rating formula")
        return None
    model = LinearRegression().fit(X[ok], y[ok])
    print(f"  rating stand-in fitted on {ok.sum()} player-maps, R^2 = {model.score(X[ok], y[ok]):.2f}")
    return model


def add_proxy_ratings(grid, model):
    out = []
    for stats in grid["player_stats"]:
        ratings = {}
        for p, st in json.loads(stats).items():
            x = per_round(st)
            if model is not None and not np.isnan(x).any():
                ratings[p] = float(model.predict([x])[0])
            else:  # fallback: kills per round relative to the average 0.72
                ratings[p] = x[0] / 0.72 * 0.6 + (1 - x[1]) / 0.28 * 0.4 * 0.5 + 0.2
        out.append(json.dumps(ratings))
    grid = grid.copy()
    grid["player_ratings"] = out
    grid["avg_rating"] = [np.mean(list(json.loads(r).values())) for r in out]
    return grid


def unify_team_names(maps):
    """Give a team the same name in every source: same name ignoring case, or (for the
    qualifier teams) 3+ of the same players as a team seen in the 120 days before."""
    maps = maps.copy()
    lower = {}
    for name in maps.sort_values("date", ascending=False)["team"]:
        lower.setdefault(name.lower().replace("team ", "").strip(), name)
    maps["team"] = maps["team"].map(lambda n: lower[n.lower().replace("team ", "").strip()])

    renames = {}
    vlr = maps[maps["source"] == "vlr"]
    other = maps[maps["source"] != "vlr"]
    for team, g in vlr.groupby("team"):
        if team in set(other["team"]):
            continue
        start = g["date"].min()
        roster = set("|".join(g["players"]).split("|"))
        recent = other[(other["date"] < start) & (other["date"] >= start - pd.Timedelta(days=120))]
        best, best_n = None, 0
        for t, h in recent.groupby("team"):
            n = len(roster & set(h.sort_values("date").tail(3)["players"].str.cat(sep="|").split("|")))
            if n > best_n:
                best, best_n = t, n
        if best_n >= 3 and best not in set(vlr["team"]):
            renames[best] = team
    if renames:
        print(f"  same team, new name: {renames}")
    maps["team"] = maps["team"].replace(renames)
    maps["opp"] = maps["opp"].replace(renames)
    return maps


def main(dst):
    export = pd.read_parquet("data/maps.parquet")
    export["tier"], export["best_of"], export["source"] = 1, np.nan, "export"
    vlr = pd.read_parquet("data/maps_vlr.parquet")
    try:
        grid = pd.read_parquet("data/maps_grid.parquet")
        grid = add_proxy_ratings(grid, fit_rating_proxy(export, grid))
        grid = grid[grid["date"] > EXPORT_END]  # the export already has everything up to Santiago
    except FileNotFoundError:
        print("  no data/maps_grid.parquet yet: merging without GRID")
        grid = pd.DataFrame(columns=COLUMNS)

    maps = pd.concat([d[COLUMNS] for d in (export, grid, vlr) if len(d)], ignore_index=True)
    maps["match_id"] = maps["match_id"].astype(str)
    maps = unify_team_names(maps)

    # sanity: every map has exactly two teams
    per_map = maps.groupby(["match_id", "map"])["team"].nunique()
    bad = per_map[per_map != 2]
    maps = maps.set_index(["match_id", "map"]).drop(index=bad.index).reset_index()
    maps = maps.sort_values(["date", "match_id", "first_row_id", "team"]).reset_index(drop=True)
    maps.to_parquet(dst, index=False)
    print(f"wrote {len(maps)} team-map rows to {dst} (dropped {len(bad)} broken maps)")
    print(maps.groupby("source")["date"].agg(["min", "max", "count"]).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
