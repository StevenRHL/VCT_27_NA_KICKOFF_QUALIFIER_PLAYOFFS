"""Machine-learning model for each player: predicts how well a player will play on the next map.

Usage:
    python src/player_model.py data/maps_all.parquet data/features_all.parquet data/player_model.parquet

For every player on every map it looks only at that player's earlier maps:
    recent rating (30- and 90-day half-life), career rating, maps played, days since last map,
    how strong the opponents were that they put those numbers up against,
    and how strong this map's opponent and their own team are (Elo, known before the map).
The target is the rating they actually got on the map (VLR rating, or the GRID stand-in).

Walk-forward: the model is refit every quarter on maps before that quarter only, then predicts
the quarter, so no map is ever predicted by a model that saw it.

Output: one row per (match, map, team) with the five players' predicted ratings and their mean.
"""
import json
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from xgboost import XGBRegressor

import players as players_mod

PLAYER_FEATURES = ["ew30", "ew90", "career", "log_maps", "days_off", "opp_elo_faced",
                   "opp_elo", "own_elo", "elo_gap", "tier", "rating_last_event", "rating_last_3_events"]
PRIOR_RATING, PRIOR_MAPS = 1.0, 3   # a player with no history is treated as average


def player_rows(maps, feats):
    """One row per player per map, with that map's Elo for both teams (from features.py)."""
    elo = {}
    for r in feats.itertuples():
        elo[(r.match_id, r.map, r.team_a)] = (r.elo_k32_a, r.elo_k32_b)
        elo[(r.match_id, r.map, r.team_b)] = (r.elo_k32_b, r.elo_k32_a)
    rows = []
    for r in maps.itertuples():
        own, opp = elo.get((r.match_id, r.map, r.team), (np.nan, np.nan))
        ratings = json.loads(r.player_ratings) if isinstance(r.player_ratings, str) else {}
        for p in r.players.split("|"):
            rt = ratings.get(p, np.nan)
            rows.append({"player": p, "date": r.date, "match_id": r.match_id, "map": r.map, "team": r.team,
                         "rating": rt if rt == rt else np.nan, "own_elo": own, "opp_elo": opp,
                         "tier": getattr(r, "tier", 1), "tournament": r.tournament})
    return pd.DataFrame(rows).sort_values(["player", "date"]).reset_index(drop=True)


def as_of_features(df):
    """Each player's numbers from their earlier maps only (earlier dates, never the same day)."""
    out = {c: np.full(len(df), np.nan) for c in PLAYER_FEATURES if c not in ("opp_elo", "own_elo", "tier")}
    for _, idx in df.groupby("player").indices.items():
        g = df.iloc[idx]
        dates, ratings, opp = g["date"].values, g["rating"].values, g["opp_elo"].values
        tours = g["tournament"].values
        for j, i in enumerate(idx):
            prev = (dates < dates[j]) & ~np.isnan(ratings)
            n = prev.sum()
            age = (dates[j] - dates[prev]) / np.timedelta64(1, "D")
            r = ratings[prev]
            for col, half in (("ew30", 30), ("ew90", 90)):
                w = 0.5 ** (age / half)
                out[col][i] = (np.sum(w * r) + PRIOR_RATING * PRIOR_MAPS * 0.2) / (np.sum(w) + PRIOR_MAPS * 0.2)
            out["career"][i] = (r.sum() + PRIOR_RATING * PRIOR_MAPS) / (n + PRIOR_MAPS)
            out["log_maps"][i] = np.log1p(n)
            out["days_off"][i] = min(age.min(), 120) if n else 120
            faced = opp[prev][age <= 180]
            faced = faced[~np.isnan(faced)]
            out["opp_elo_faced"][i] = faced.mean() if len(faced) else 1300.0
            # the player's own rating over their most recent event(s), on any team
            evs = list(dict.fromkeys(tours[prev][::-1]))   # most recent event first
            for col, n_ev in (("rating_last_event", 1), ("rating_last_3_events", 3)):
                rr = r[np.isin(tours[prev], evs[:n_ev])]
                out[col][i] = (rr.sum() + PRIOR_RATING * PRIOR_MAPS) / (len(rr) + PRIOR_MAPS)
    for c, v in out.items():
        df[c] = v
    df["elo_gap"] = df["own_elo"] - df["opp_elo"]
    return df


def make_model(kind):
    if kind == "xgb":
        return XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, min_child_weight=50,
                            subsample=0.8, colsample_bytree=0.8, random_state=37)
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=4,
                                         min_samples_leaf=50, random_state=37)


def walk_forward(df, kind="hgb", features=PLAYER_FEATURES, first_cutoff="2024-01-01"):
    """Refit each quarter on everything before it; predict that quarter. Returns the predictions."""
    pred = df["ew90"].copy()  # before the first cutoff: just the player's recent rating
    cutoffs = list(pd.date_range(first_cutoff, df["date"].max() + pd.Timedelta(days=92), freq="QS"))
    for lo, hi in zip(cutoffs[:-1], cutoffs[1:]):
        train = df[(df["date"] < lo) & df["rating"].notna()]
        model = make_model(kind).fit(train[features], train["rating"])
        part = (df["date"] >= lo) & (df["date"] < hi)
        if part.any():
            pred[part] = model.predict(df.loc[part, features])
    return pred


def main(maps_path, feats_path, dst):
    maps = players_mod.canonical(pd.read_parquet(maps_path))
    maps["match_id"] = maps["match_id"].astype(str)
    feats = pd.read_parquet(feats_path)
    feats["match_id"] = feats["match_id"].astype(str)

    df = as_of_features(player_rows(maps, feats))
    # HistGradientBoosting vs XGBoost on the same walk-forward; the one with the lower error is kept
    scored = (df["date"] >= "2025-01-01") & df["rating"].notna()
    mae = {}
    for kind in ("hgb", "xgb"):
        df[f"pred_{kind}"] = walk_forward(df, kind)
        mae[kind] = (df.loc[scored, f"pred_{kind}"] - df.loc[scored, "rating"]).abs().mean()
    best = min(mae, key=mae.get)
    df["predicted"] = df[f"pred_{best}"]
    mae_recent = (df.loc[scored, "ew90"] - df.loc[scored, "rating"]).abs().mean()
    print(f"player model, maps since 2025 it never trained on: error HistGB {mae['hgb']:.4f}, "
          f"XGBoost {mae['xgb']:.4f} rating points, using {best} (just using recent rating: {mae_recent:.4f})")

    team = (df.groupby(["match_id", "map", "team"])
              .agg(player_model=("predicted", "mean"),
                   player_predictions=("predicted", lambda s: json.dumps(
                       dict(zip(df.loc[s.index, "player"], s.round(3)))))).reset_index())
    team.to_parquet(dst, index=False)
    print(f"wrote predicted team ratings for {len(team)} team-maps to {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
