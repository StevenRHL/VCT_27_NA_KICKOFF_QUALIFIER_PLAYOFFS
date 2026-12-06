"""Do players get better or worse after changing org?

Usage:
    from transfers import player_maps, find_moves, summary

A "stint" is a run of maps for one org (QoR and QoR Gaming count as one org). A move is two stints in a row
at different orgs, each with at least MIN_STINT maps, so stand-ins and one-off events don't count.
For each move we compare the last WINDOW maps before it with the first WINDOW maps after it on:
    raw rating       the VLR rating (or GRID's stand-in) they actually put up
    adjusted rating  raw minus what the opponents' Elo is worth (weaker opponents inflate raw rating)
    opponent Elo     how strong the teams they faced were
"""
import json

import numpy as np
import pandas as pd

from features import RATING_PER_ELO
from players import canonical, org

MIN_STINT = 10
WINDOW = 30


def player_maps(maps, feats):
    """One row per player per map: rating, opponent's Elo before the map, event tier."""
    maps = canonical(maps)
    maps["match_id"] = maps["match_id"].astype(str)
    feats = feats.assign(match_id=feats["match_id"].astype(str))
    opp_elo = {}
    for r in feats.itertuples():
        opp_elo[(r.match_id, r.map, r.team_a)] = r.elo_k32_b
        opp_elo[(r.match_id, r.map, r.team_b)] = r.elo_k32_a
    rows = []
    for r in maps.itertuples():
        ratings = json.loads(r.player_ratings) if isinstance(r.player_ratings, str) else {}
        oe = opp_elo.get((r.match_id, r.map, r.team), np.nan)
        for p in r.players.split("|"):
            rt = ratings.get(p)
            rows.append({"player": p, "date": r.date, "team": r.team, "org": org(r.team), "tier": r.tier,
                         "won": r.won, "rating": np.nan if rt is None else rt, "opp_elo": oe,
                         "first_row_id": r.first_row_id})
    df = pd.DataFrame(rows).sort_values(["player", "date", "first_row_id"]).reset_index(drop=True)
    df["adj_rating"] = df["rating"] - RATING_PER_ELO * (df["opp_elo"] - 1500)
    return df


def stints(g):
    """Consecutive runs of the same org for one player."""
    run = (g["org"] != g["org"].shift()).cumsum()
    return [s for _, s in g.groupby(run, sort=True)]


def find_moves(pm):
    rows = []
    for player, g in pm.groupby("player", sort=False):
        ss = [s for s in stints(g) if len(s) >= MIN_STINT]
        for before, after in zip(ss[:-1], ss[1:]):
            if before["org"].iloc[0] == after["org"].iloc[0]:
                continue   # a short stand-in stint elsewhere in between, same org either side
            b = before[before["rating"].notna()].tail(WINDOW)
            a = after[after["rating"].notna()].head(WINDOW)
            if len(b) < MIN_STINT or len(a) < MIN_STINT:
                continue
            rows.append({
                "player": player, "from_team": before["team"].iloc[-1], "to_team": after["team"].iloc[0],
                "moved": after["date"].iloc[0].date(),
                "from_tier": int(b["tier"].mode().iloc[0]), "to_tier": int(a["tier"].mode().iloc[0]),
                "maps_before": len(b), "maps_after": len(a),
                "raw_before": b["rating"].mean(), "raw_after": a["rating"].mean(),
                "adj_before": b["adj_rating"].mean(), "adj_after": a["adj_rating"].mean(),
                "opp_elo_before": b["opp_elo"].mean(), "opp_elo_after": a["opp_elo"].mean(),
                "wr_before": b["won"].mean(), "wr_after": a["won"].mean(),
            })
    m = pd.DataFrame(rows)
    if len(m):
        m["raw_change"] = m["raw_after"] - m["raw_before"]
        m["adj_change"] = m["adj_after"] - m["adj_before"]
        m["opp_elo_change"] = m["opp_elo_after"] - m["opp_elo_before"]
        m["direction"] = np.select([m["to_tier"] > m["from_tier"], m["to_tier"] < m["from_tier"]],
                                   ["down a tier", "up a tier"], "same tier")
    return m


def summary(m, by=None):
    """Mean change with a 95% interval, and the share who improved."""
    def one(g):
        n = len(g)
        se = g["adj_change"].std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        return pd.Series({
            "moves": n,
            "raw_change": g["raw_change"].mean(),
            "adj_change": g["adj_change"].mean(),
            "adj_95%": f"±{1.96 * se:.3f}" if se == se else "",
            "improved_adj": (g["adj_change"] > 0).mean(),
            "opp_elo_change": g["opp_elo_change"].mean(),
        })
    if by is None:
        return one(m).to_frame("all moves").T
    return m.groupby(by, observed=True).apply(one, include_groups=False)


def expected_change(m):
    """What a typical mover would do: fitted on how good they were before (high-rated players tend to drop,
    low ones rise: regression to the mean) and the tier direction (moving down inflates rating, since Elo
    can't fully take out opponent strength across tiers). `adj_change` minus this = beat expectations."""
    X = np.column_stack([np.ones(len(m)), m["adj_before"],
                         m["direction"] == "down a tier", m["direction"] == "up a tier"]).astype(float)
    coef, *_ = np.linalg.lstsq(X, m["adj_change"].values, rcond=None)
    return X @ coef


def career(pm, player):
    """Every stint for one player: team, dates, maps, tier, rating."""
    g = pm[pm["player"] == player]
    rows = []
    for s in stints(g):
        rows.append({"team": s["team"].iloc[-1], "from": s["date"].iloc[0].date(), "to": s["date"].iloc[-1].date(),
                     "maps": len(s), "tier": int(s["tier"].mode().iloc[0]), "win_rate": s["won"].mean(),
                     "rating": s["rating"].mean(), "adj_rating": s["adj_rating"].mean()})
    return pd.DataFrame(rows)
