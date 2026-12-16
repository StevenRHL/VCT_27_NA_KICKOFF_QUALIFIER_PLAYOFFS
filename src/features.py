"""As-of feature builder: every feature for a map uses only maps from earlier dates.

Usage:
    python src/features.py data/maps.parquet data/features.parquet

Output: one row per map, oriented as team A vs team B (A = alphabetically first),
with `*_diff` columns (A minus B) and the label `a_won`.
"""
import json
import sys
from bisect import bisect_left
from collections import defaultdict

import numpy as np
import pandas as pd

import event_rating
import players as players_mod

MAP_EVENTS = 4               # event windows: map stats over the team's last 4 events
ROUND_EVENTS = 2             # round stats (pistol, first kills, full buys) and player rating over the last 2

ELO_KS = (16, 24, 32, 48)
SEASON_CARRYOVER = 0.75      # each new year, Elo keeps 75% of its distance from 1500
WINDOW_DAYS = 180            # recent-form window for round-level stats
MAP_WINDOW_DAYS = 365        # map pools rotate slowly, so a longer window
FORM_HALF_LIFE = 30.0        # days
TIER_START_ELO = {1: 1500.0, 2: 1400.0, 3: 1300.0}   # a brand-new team's starting Elo by tier
PLAYER_K = 24                # player Elo: every player on the team moves with the map result
KNOWN_PLAYER_MAPS = 10       # a player is "known" after this many maps of history
H2H_DAYS = 365               # head-to-head looks back a year
H2H_PRIOR_MAPS = 3           # head-to-head is pulled toward 50/50 as if they'd split 3 maps
PLAYER_DAYS = 365            # player history (experience, map comfort, tier-1 share) looks back a year
RATING_PER_ELO = -0.000183   # a player's rating goes up ~0.018 per 100 Elo weaker opponent (fit on 12k maps)


def head_to_head(h2h, team, opp, date):
    """Team's map win rate against this exact opponent over the last year, shrunk to 0.5."""
    past = [won for d, won in h2h.get((team, opp), []) if (date - d).days <= H2H_DAYS]
    return shrink(sum(past), len(past), 0.5, H2H_PRIOR_MAPS), len(past)


def shrink(successes, trials, prior_mean, prior_weight):
    return (successes + prior_mean * prior_weight) / (trials + prior_weight)


class TeamState:
    def __init__(self):
        self.elo = {k: 1500.0 for k in ELO_KS}
        self.last_year = None
        self.seen = False
        self.history = []   # dicts, one per map played


def player_recent(log, date):
    """A player's maps in the last PLAYER_DAYS days, newest first (log is in date order)."""
    out = []
    for e in reversed(log):
        if (date - e["date"]).days > PLAYER_DAYS:
            break
        out.append(e)
    return out


def player_features(players, map_name, date, player_log):
    """Player history that follows each of the five across every team they've played for."""
    exp, t1, on_map, adj = [], [], [], []
    for p in players:
        log = player_log[p]
        recent = player_recent(log, date)
        exp.append(np.log1p(len(log)))
        t1.append(shrink(sum(e["tier"] == 1 for e in recent), len(recent), 0.0, 5))
        rated = [e for e in recent if e["rating"] == e["rating"]]
        overall = shrink(sum(e["rating"] for e in rated), len(rated), 1.0, 5)
        m = [e["rating"] for e in rated if e["map"] == map_name]
        on_map.append(shrink(sum(m), len(m), overall, 5))
        # rating minus what playing against that opponent's Elo is worth
        adj.append(shrink(sum(e["rating"] - RATING_PER_ELO * (e["opp_elo"] - 1500) for e in rated),
                          len(rated), 1.0, 5))
    if not players:
        return {"player_exp": 0.0, "player_t1_share": 0.0, "player_map_rating": 1.0, "player_adj_rating": 1.0}
    return {"player_exp": float(np.mean(exp)), "player_t1_share": float(np.mean(t1)),
            "player_map_rating": float(np.mean(on_map)), "player_adj_rating": float(np.mean(adj))}


def team_features(state, players, map_name, date, player_hist, player_elo, tier=1, player_log=None):
    h = state.history
    recent = [r for r in h if (date - r["date"]).days <= WINDOW_DAYS]
    year = [r for r in h if (date - r["date"]).days <= MAP_WINDOW_DAYS]
    on_map = [r for r in year if r["map"] == map_name]

    overall_wr = shrink(sum(r["won"] for r in year), len(year), 0.5, 4)
    overall_rd = np.mean([r["round_diff"] for r in year]) if year else 0.0
    map_n = len(on_map)
    map_wr = shrink(sum(r["won"] for r in on_map), map_n, overall_wr, 5)
    map_rd = (sum(r["round_diff"] for r in on_map) + overall_rd * 5) / (map_n + 5)

    # opponent-adjusted: results minus what Elo expected, so beating much weaker teams adds ~0
    adj_wr = sum(r["won"] - r["expected"] for r in year) / (len(year) + 5)

    weights = [0.5 ** ((date - r["date"]).days / FORM_HALF_LIFE) for r in h]
    form = shrink(sum(w * r["won"] for w, r in zip(weights, h)), sum(weights), 0.5, 2)

    pistol = shrink(sum(r["pistol_won"] for r in recent), sum(r["pistol_played"] for r in recent), 0.5, 10)
    fb = [r for r in recent if not np.isnan(r["fullbuy_played"])]
    fullbuy = shrink(sum(r["fullbuy_won"] for r in fb), sum(r["fullbuy_played"] for r in fb), 0.5, 20)
    fk_share = shrink(sum(r["first_kills"] for r in recent),
                      sum(r["first_kills"] + r["first_deaths"] for r in recent), 0.5, 20)

    # Player-based strength: follows players across teams, so transfers and new teams are covered.
    ratings = []
    for p in players:
        past = [rt for d, rt in player_hist[p] if (date - d).days <= WINDOW_DAYS]
        ratings.append((sum(past) + 1.0 * 5) / (len(past) + 5))
    player_rating = float(np.mean(ratings)) if ratings else 1.0
    # Player Elo carries strength into brand-new teams (open-qualifier rosters reshuffle a lot).
    start = TIER_START_ELO.get(tier, 1300.0)
    p_elo = float(np.mean([player_elo.get(p, start) for p in players])) if players else start
    known = (sum(len(player_hist[p]) >= KNOWN_PLAYER_MAPS for p in players) / len(players)) if players else 0.0

    last10 = h[-10:]
    slots = [p for r in last10 for p in r["players"]]
    continuity = (sum(p in players for p in slots) / len(slots)) if slots else 0.0
    rest = min((date - h[-1]["date"]).days, 60) if h else 60

    out = {f"elo_k{k}": state.elo[k] for k in ELO_KS}
    out.update({
        "map_wr": map_wr, "map_round_diff": map_rd, "map_experience": np.log1p(map_n),
        "form": form, "pistol_wr": pistol, "fullbuy_wr": fullbuy, "fk_share": fk_share,
        "player_rating": player_rating, "roster_continuity": continuity, "days_rest": rest,
        "neutral_wr": overall_wr, "player_elo": p_elo, "known_players": known, "tier": tier,
        "adj_wr": adj_wr,
    })
    if player_log is not None:
        out.update(player_features(players, map_name, date, player_log))
    return out


def event_window_features(state, team_events, players, map_name, player_ev):
    """The same team stats as team_features, but over the team's last few events instead of days."""
    h = state.history
    map_evs, round_evs = set(team_events[-MAP_EVENTS:]), set(team_events[-ROUND_EVENTS:])
    year = [r for r in h if r["tournament"] in map_evs]
    recent = [r for r in h if r["tournament"] in round_evs]
    on_map = [r for r in year if r["map"] == map_name]
    overall_wr = shrink(sum(r["won"] for r in year), len(year), 0.5, 4)
    fb = [r for r in recent if not np.isnan(r["fullbuy_played"])]
    ratings = []
    for p in players:
        evs = player_ev[p]["events"][-ROUND_EVENTS:]
        past = [rt for e in evs for rt in player_ev[p]["ratings"][e]]
        ratings.append((sum(past) + 1.0 * 5) / (len(past) + 5))
    return {
        "map_wr_ev": shrink(sum(r["won"] for r in on_map), len(on_map), overall_wr, 5),
        "pistol_wr_ev": shrink(sum(r["pistol_won"] for r in recent), sum(r["pistol_played"] for r in recent), 0.5, 10),
        "fullbuy_wr_ev": shrink(sum(r["fullbuy_won"] for r in fb), sum(r["fullbuy_played"] for r in fb), 0.5, 20),
        "fk_share_ev": shrink(sum(r["first_kills"] for r in recent),
                              sum(r["first_kills"] + r["first_deaths"] for r in recent), 0.5, 20),
        "player_rating_ev": float(np.mean(ratings)) if ratings else 1.0,
    }


def main(src, dst):
    maps = players_mod.canonical(pd.read_parquet(src))
    maps["players_list"] = maps["players"].str.split("|")
    if "tier" not in maps:
        maps["tier"] = 1          # the original VLR export is all partnered-league events
    maps["tier"] = maps["tier"].fillna(1).astype(int)
    if "best_of" not in maps:
        maps["best_of"] = np.nan
    teams = defaultdict(TeamState)
    player_hist = defaultdict(list)
    player_elo = {}
    player_log = defaultdict(list)   # player -> [{date, map, tier, rating, opp_elo}], every team
    h2h = defaultdict(list)      # (team, opponent) -> [(date, won)]
    ev = event_rating.EventElo()  # event-based rating: carries per event, not per year
    gl = event_rating.EventGlicko()   # same events as Glicko-2: rating plus how sure it is (RD)
    player_ev = defaultdict(lambda: {"events": [], "ratings": defaultdict(list)})   # player -> events, ratings per event
    rows = []

    for date, day in maps.groupby("date", sort=True):
        # each team's first map of a new event starts that event (pull toward its tier mean)
        for (t, tourn), g in day.groupby(["team", "tournament"], sort=False):
            ev.enter(t, tourn, g["tier"].min(), date)
            gl.enter(t, tourn, g["tier"].min(), date)
        # A team seen for the first time starts at its tier's Elo, not 1500.
        for t, tier in day.groupby("team")["tier"].min().items():
            s = teams[t]
            if not s.seen:
                s.elo = {k: TIER_START_ELO.get(tier, 1300.0) for k in ELO_KS}
                s.seen = True
        # Season reset on the first match of each calendar year.
        for t in set(day["team"]):
            s = teams[t]
            if s.last_year is not None and s.last_year != date.year:
                for k in ELO_KS:
                    s.elo[k] = 1500 + SEASON_CARRYOVER * (s.elo[k] - 1500)
            s.last_year = date.year

        # rank: where each team's Elo sits among teams active in the last 180 days (0 = bottom, 1 = top)
        active = sorted(s.elo[32] for s in teams.values()
                        if s.history and (date - s.history[-1]["date"]).days <= WINDOW_DAYS)

        def elo_rank(state):
            return bisect_left(active, state.elo[32]) / len(active) if active else 0.5

        # 1) features from the state at the start of the day
        for (match_id, map_name), g in day.groupby(["match_id", "map"], sort=False):
            if len(g) != 2:
                continue
            a, b = sorted(g.to_dict("records"), key=lambda r: r["team"])
            fa = team_features(teams[a["team"]], a["players_list"], map_name, date, player_hist,
                               player_elo, a["tier"], player_log)
            fb = team_features(teams[b["team"]], b["players_list"], map_name, date, player_hist,
                               player_elo, b["tier"], player_log)
            for f, r in ((fa, a), (fb, b)):
                f.update(ev.features(r["team"]))
                f.update(gl.features(r["team"]))
                f.update(event_window_features(teams[r["team"]], ev.teams[r["team"]].events,
                                               r["players_list"], map_name, player_ev))
            fa["elo_rank"], fb["elo_rank"] = elo_rank(teams[a["team"]]), elo_rank(teams[b["team"]])
            fa["h2h_wr"], n_h2h = head_to_head(h2h, a["team"], b["team"], date)
            fb["h2h_wr"] = 1 - fa["h2h_wr"]
            row = {
                "match_id": match_id, "map": map_name, "date": date, "tournament": a["tournament"],
                "stage": a["stage"], "first_row_id": a["first_row_id"], "international": a["international"],
                "best_of": a["best_of"], "event_tier": max(a["tier"], b["tier"]),
                "team_a": a["team"], "team_b": b["team"], "a_won": a["won"],
                "a_series_maps": a["maps_won_in_series"], "b_series_maps": b["maps_won_in_series"],
                "h2h_maps": n_h2h,
                "glicko_logit_diff": gl.pair_logit(a["team"], b["team"]),   # already A minus B
            }
            for key in fa:
                row[f"{key}_a"] = fa[key]
                row[f"{key}_b"] = fb[key]
                row[f"{key}_diff"] = fa[key] - fb[key]
            rows.append(row)

        # 2) then update state with the day's results
        for (match_id, map_name), g in day.groupby(["match_id", "map"], sort=False):
            if len(g) != 2:
                continue
            a, b = g.to_dict("records")
            elo_a, elo_b = teams[a["team"]].elo[32], teams[b["team"]].elo[32]
            expected = {a["team"]: 1 / (1 + 10 ** ((elo_b - elo_a) / 400))}
            expected[b["team"]] = 1 - expected[a["team"]]
            for r, opp_elo in ((a, elo_b), (b, elo_a)):
                ratings = json.loads(r["player_ratings"]) if isinstance(r["player_ratings"], str) else {}
                for p in r["players_list"]:
                    rt = ratings.get(p, float("nan"))
                    player_log[p].append({"date": date, "map": map_name, "tier": r["tier"],
                                          "rating": rt if rt is not None else float("nan"),
                                          "opp_elo": opp_elo})
            for rating in (ev, gl):
                rating.update(a["team"], b["team"], a["won"], a["tournament"], a["international"],
                              max(a["tier"], b["tier"]), a["best_of"], a["rounds_won"], a["rounds_lost"])
            h2h[(a["team"], b["team"])].append((date, a["won"]))
            h2h[(b["team"], a["team"])].append((date, b["won"]))
            for k in ELO_KS:
                ea = 1 / (1 + 10 ** ((teams[b["team"]].elo[k] - teams[a["team"]].elo[k]) / 400))
                delta = k * (a["won"] - ea)
                teams[a["team"]].elo[k] += delta
                teams[b["team"]].elo[k] -= delta
            # player Elo: each side's five move together, starting at their team's tier Elo
            for r in (a, b):
                for p in r["players_list"]:
                    player_elo.setdefault(p, TIER_START_ELO.get(r["tier"], 1300.0))
            ea_p = np.mean([player_elo[p] for p in a["players_list"]])
            eb_p = np.mean([player_elo[p] for p in b["players_list"]])
            delta_p = PLAYER_K * (a["won"] - 1 / (1 + 10 ** ((eb_p - ea_p) / 400)))
            for p in a["players_list"]:
                player_elo[p] += delta_p
            for p in b["players_list"]:
                player_elo[p] -= delta_p
            for r in (a, b):
                teams[r["team"]].history.append({
                    "date": date, "map": map_name, "won": r["won"], "expected": expected[r["team"]],
                    "round_diff": r["rounds_won"] - r["rounds_lost"],
                    "pistol_won": r["pistol_won"], "pistol_played": r["pistol_played"],
                    "fullbuy_won": r["fullbuy_won"], "fullbuy_played": r["fullbuy_played"],
                    "first_kills": r["first_kills"], "first_deaths": r["first_deaths"],
                    "players": r["players_list"], "tournament": r["tournament"],
                })
        for t in set(day["team"]):
            ev.teams[t].last_date = date
        gl.end_day(date)
        # each player's own VLR rating on each map, kept across team changes
        for r in day.to_dict("records"):
            for p, rating in json.loads(r["player_ratings"]).items():
                if rating == rating:  # skip NaN
                    player_hist[p].append((date, rating))
                    pe = player_ev[p]
                    if r["tournament"] not in pe["ratings"]:
                        pe["events"].append(r["tournament"])
                    pe["ratings"][r["tournament"]].append(rating)

    out = pd.DataFrame(rows)
    out.to_parquet(dst, index=False)
    print(f"wrote {len(out)} map rows with {sum(c.endswith('_diff') for c in out.columns)} diff features to {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
