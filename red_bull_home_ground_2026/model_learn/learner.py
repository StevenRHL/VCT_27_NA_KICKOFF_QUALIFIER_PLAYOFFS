"""Tier learner: series Elo plus a learned gap between VCT partner teams and open-qualifier (OQ) teams.

P(A wins) = 1 / (1 + 10^(-(R_A - R_B + g*s)/400)),  s = +1 partner vs OQ, -1 OQ vs partner, 0 same tier.
The gap g works like home advantage in football Elo, and is re-fit after every event, so each new event
builds on what earlier ones taught it. Everything it learns is saved in learning/.

Usage:
    python red_bull_home_ground_2026/model_learn/learner.py learn data/events/red_bull_home_ground_2026.csv --weight 0.5
    python red_bull_home_ground_2026/model_learn/learner.py learn <csv> --weight 1.0 --force   # re-learn, rebuilt from scratch
    python red_bull_home_ground_2026/model_learn/learner.py predict "FNATIC" "ENVY" --bo 3
    python red_bull_home_ground_2026/model_learn/learner.py report
    python red_bull_home_ground_2026/model_learn/learner.py reset
"""
import argparse
import json
import shutil
from datetime import datetime

import numpy as np
import pandas as pd

# Work from the project folder, wherever this is launched from
import os, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
os.chdir(ROOT)

LEARN = pathlib.Path("learning")               # state.json, series_log.csv, snapshots/
TIERS_FILE = pathlib.Path(__file__).resolve().parent / "team_tiers.json"
HISTORY_FILE = pathlib.Path("data/features_all.parquet")   # the repo's map-level Elo (elo_k32)

SETTINGS = {
    "K": 32,
    "bo_weight": {"1": 0.6, "3": 1.0, "5": 1.2},
    "g_start": 100.0,
    "g_prior_mean": 100.0,      # Gaussian prior on g
    "g_prior_sd": 75.0,
    "g_grid": [-200.0, 500.0, 0.5],
    "partner_shrink": 0.5,      # partners keep 50% of their historical Elo's distance from 1500 (rosters changed)
    "oq_start": 1500.0,         # OQ teams start at 1500 on their own scale
}
LOG_COLUMNS = ["event", "date", "stage", "team1", "team2", "tier1", "tier2", "best_of", "score1", "score2",
               "rating1", "rating2", "diff", "s", "g", "p1", "result", "weight"]


# ---------- the model ----------

def p_win(diff, g, s):
    """Chance the first team wins the series. diff = R_A - R_B on each team's own scale."""
    return 1 / (1 + 10 ** (-(diff + g * s) / 400))


def tier_sign(tier_a, tier_b):
    if tier_a == tier_b:
        return 0
    return 1 if tier_a == "partner" else -1


def fit_g(log, settings):
    """Best g on every partner-vs-OQ series so far: weighted log-likelihood + Gaussian prior, by grid search."""
    lo, hi, step = settings["g_grid"]
    grid = np.arange(lo, hi + step / 2, step)
    cross = log[log["s"] != 0]
    if cross.empty:
        return float(settings["g_prior_mean"])
    d, s = cross["diff"].to_numpy()[:, None], cross["s"].to_numpy()[:, None]
    y, w = cross["result"].to_numpy()[:, None], cross["weight"].to_numpy()[:, None]
    p = np.clip(p_win(d, grid[None, :], s), 1e-12, 1 - 1e-12)
    ll = (w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum(axis=0)
    prior = -((grid - settings["g_prior_mean"]) ** 2) / (2 * settings["g_prior_sd"] ** 2)
    return float(grid[np.argmax(ll + prior)])


def bo3_to_map(p3):
    """Single-map chance q with q^2(3 - 2q) = p3 (bisection; the curve is increasing)."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mid * mid * (3 - 2 * mid) < p3 else (lo, mid)
    return (lo + hi) / 2


def series_chance(p3, best_of):
    """Ratings are series-level (mostly Bo3): convert to Bo1 / Bo5 through the single-map chance."""
    if best_of == 3:
        return p3
    q = bo3_to_map(p3)
    return q if best_of == 1 else q ** 3 * (10 - 15 * q + 6 * q * q)


# ---------- tiers and starting ratings ----------

def load_tiers():
    raw = json.loads(TIERS_FILE.read_text())
    return {team: tier for tier, teams in raw.items() for team in teams}


_warned = set()


def tier_of(team, tiers):
    if team not in tiers:
        if team not in _warned:
            print(f"⚠️  {team} is not in team_tiers.json, treating it as open_qualifier")
            _warned.add(team)
        return "open_qualifier"
    return tiers[team]


_history = {}


def historical_elo(before=None):
    """Latest team Elo (k = 32) per team from the repo's map history, keyed by lower-case name.
    With `before` (a date), only maps played before that day count, so a replay stays blind."""
    if before not in _history:
        _history[before] = {}
        if HISTORY_FILE.exists():
            f = pd.read_parquet(HISTORY_FILE, columns=["date", "team_a", "team_b", "elo_k32_a", "elo_k32_b"])
            if before is not None:
                f = f[f["date"] < pd.Timestamp(before)]
            both = pd.concat([f[["date", "team_a", "elo_k32_a"]].set_axis(["date", "team", "elo"], axis=1),
                              f[["date", "team_b", "elo_k32_b"]].set_axis(["date", "team", "elo"], axis=1)],
                             ignore_index=True)
            both["key"] = both["team"].str.lower()
            last = both.sort_values("date", kind="stable").groupby("key").tail(1)
            _history[before].update(zip(last["key"], last["elo"].astype(float)))
    return _history[before]


def start_rating(team, tier, settings):
    if tier == "partner":
        elo = historical_elo().get(team.lower())
        if elo is not None:
            return 1500 + settings["partner_shrink"] * (elo - 1500)
        return 1500.0
    return settings["oq_start"]


# ---------- saving and loading ----------

def new_state():
    return {"ratings": {}, "tiers": {}, "start_ratings": {}, "g": SETTINGS["g_start"],
            "settings": json.loads(json.dumps(SETTINGS)), "events": []}


def load():
    state_file, log_file = LEARN / "state.json", LEARN / "series_log.csv"
    state = json.loads(state_file.read_text()) if state_file.exists() else new_state()
    log = pd.read_csv(log_file) if log_file.exists() else pd.DataFrame(columns=LOG_COLUMNS)
    return state, log


def save(state, log):
    LEARN.mkdir(parents=True, exist_ok=True)
    (LEARN / "state.json").write_text(json.dumps(state, indent=2))
    log.to_csv(LEARN / "series_log.csv", index=False)


def snapshot(label):
    state_file = LEARN / "state.json"
    if state_file.exists():
        snaps = LEARN / "snapshots"
        snaps.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        shutil.copy(state_file, snaps / f"{stamp}_before_{label}.json")


def wipe():
    for f in ("state.json", "series_log.csv"):
        (LEARN / f).unlink(missing_ok=True)


# ---------- learning one event ----------

def learn_event(state, log, csv_path, weight, start=start_rating):
    """Predict every series before seeing it, log it, update ratings; then re-fit g. Returns the new log.
    `start(team, tier, settings)` gives a new team's first rating (the per-match scripts can swap it)."""
    settings, tiers = state["settings"], load_tiers()
    series = csv_path if isinstance(csv_path, pd.DataFrame) else pd.read_csv(csv_path)   # rows or a CSV
    series = series.assign(_order=range(len(series))).sort_values(["date", "_order"], kind="stable")
    event = series["event"].iloc[0]
    g_before, rows = state["g"], []
    for r in series.itertuples():
        for team in (r.team1, r.team2):
            if team not in state["ratings"]:
                tier = tier_of(team, tiers)
                state["tiers"][team] = tier
                state["ratings"][team] = state["start_ratings"][team] = start(team, tier, settings)
        t1, t2 = state["tiers"][r.team1], state["tiers"][r.team2]
        r1, r2 = state["ratings"][r.team1], state["ratings"][r.team2]
        s = tier_sign(t1, t2)
        p = p_win(r1 - r2, state["g"], s)      # the prediction, made before the result is used
        result = int(r.score1 > r.score2)
        w = weight * settings["bo_weight"][str(int(r.best_of))]
        rows.append({"event": event, "date": r.date, "stage": r.stage, "team1": r.team1, "team2": r.team2,
                     "tier1": t1, "tier2": t2, "best_of": int(r.best_of), "score1": int(r.score1),
                     "score2": int(r.score2), "rating1": r1, "rating2": r2, "diff": r1 - r2, "s": s,
                     "g": state["g"], "p1": p, "result": result, "weight": w})
        delta = settings["K"] * w * (result - p)
        state["ratings"][r.team1] += delta
        state["ratings"][r.team2] -= delta

    new = pd.DataFrame(rows, columns=LOG_COLUMNS)
    log = new if log.empty else pd.concat([log, new], ignore_index=True)
    state["g"] = fit_g(log, settings)

    p = np.clip(new["p1"].to_numpy(), 1e-12, 1 - 1e-12)
    y = new["result"].to_numpy()
    state["events"].append({
        "event": event, "csv": "(in memory)" if isinstance(csv_path, pd.DataFrame) else str(csv_path),
        "weight": weight, "series": len(new),
        "accuracy": float(np.mean((p >= 0.5) == (y == 1))),
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "g_before": g_before, "g_after": state["g"],
    })
    return log


# ---------- printing ----------

def partner_scale(state):
    """Every team on the partner scale: OQ ratings minus g."""
    g = state["g"]
    return {t: r - (g if state["tiers"][t] == "open_qualifier" else 0) for t, r in state["ratings"].items()}


def print_power_ranking(state):
    print(f"\n🏅 Power ranking (partner scale: OQ rating minus g = {state['g']:.1f})")
    scaled = partner_scale(state)
    for i, (team, r) in enumerate(sorted(scaled.items(), key=lambda kv: -kv[1]), 1):
        tier = "partner" if state["tiers"][team] == "partner" else "OQ"
        print(f"   {i:>2}. {team[:26]:<26} {tier:<8} {r:7.1f}   (own scale {state['ratings'][team]:.1f})")

    print("\n📊 Average rating by tier")
    for tier in ("partner", "open_qualifier"):
        teams = [t for t in state["ratings"] if state["tiers"][t] == tier]
        if teams:
            own = np.mean([state["ratings"][t] for t in teams])
            print(f"   {tier:<15} {len(teams):>2} teams   own scale {own:7.1f}   partner scale {np.mean([scaled[t] for t in teams]):7.1f}")


def print_event(state, log, event):
    info = next(e for e in state["events"] if e["event"] == event)
    new = log[log["event"] == event]
    line = "═" * 64
    print(f"\n{line}\n🎓 LEARNED  {event}  (weight {info['weight']}, {info['series']} series)\n{line}")
    print(f"   Pre-match accuracy: {info['accuracy']:.0%}   log loss: {info['log_loss']:.3f}")

    # Each OQ team against partners: won vs what the model expected before each series
    cross = new[new["s"] != 0]
    print(f"\n⚔️  Open qualifier vs partner ({len(cross)} series)")
    print(f"   {'OQ team':<26} {'series':>6} {'won':>4} {'expected':>9} {'won - exp':>10}")
    rows = []
    for r in cross.itertuples():
        oq_is_1 = r.tier1 == "open_qualifier"
        rows.append({"team": r.team1 if oq_is_1 else r.team2,
                     "won": r.result if oq_is_1 else 1 - r.result,
                     "exp": r.p1 if oq_is_1 else 1 - r.p1})
    if rows:
        table = pd.DataFrame(rows).groupby("team").agg(series=("won", "size"), won=("won", "sum"), exp=("exp", "sum"))
        table.loc["Total"] = table.sum()
        for team, t in table.iterrows():
            print(f"   {team[:26]:<26} {int(t.series):>6} {int(t.won):>4} {t.exp:>9.2f} {t.won - t.exp:>+10.2f}")

    edge = p_win(0, info["g_after"], 1)
    print(f"\n📏 Tier gap g: {info['g_before']:.1f} -> {info['g_after']:.1f}   "
          f"(a partner beats an equal-rated OQ team {edge:.0%} of the time)")
    print_power_ranking(state)


# ---------- commands ----------

def cmd_learn(csv_path, weight, force):
    csv_path = pathlib.Path(csv_path)
    event = pd.read_csv(csv_path, nrows=1)["event"].iloc[0]
    state, log = load()
    known = [e["event"] for e in state["events"]]

    if event in known and not force:
        sys.exit(f"❌ {event} has already been learned. Use --force to re-learn it (rebuilds from scratch).")

    if event in known:
        # Rebuild from scratch: replay every saved event in its original order, the forced one with its new file/weight
        plan = [(pathlib.Path(e["csv"]), e["weight"]) if e["event"] != event else (csv_path, weight)
                for e in state["events"]]
        snapshot(f"force_{event}")
        wipe()
        state, log = new_state(), pd.DataFrame(columns=LOG_COLUMNS)
        for path, w in plan:
            log = learn_event(state, log, path, w)
        print(f"🔁 Rebuilt from scratch: replayed {len(plan)} event(s)")
    else:
        snapshot(f"{len(known):02d}")
        log = learn_event(state, log, csv_path, weight)

    save(state, log)
    print_event(state, log, event)


def cmd_predict(team_a, team_b, best_of):
    state, _ = load()
    tiers = load_tiers()
    for team in (team_a, team_b):
        if team not in state["ratings"]:
            print(f"⚠️  {team} has no learned rating yet, using its starting rating")
    r = {t: state["ratings"].get(t, start_rating(t, state["tiers"].get(t) or tier_of(t, tiers), state["settings"]))
         for t in (team_a, team_b)}
    t = {x: state["tiers"].get(x) or tier_of(x, tiers) for x in (team_a, team_b)}
    p3 = p_win(r[team_a] - r[team_b], state["g"], tier_sign(t[team_a], t[team_b]))
    p = series_chance(p3, best_of)
    pick = team_a if p >= 0.5 else team_b
    line = "═" * 64
    print(f"\n{line}\n🏆 PREDICTION  Bo{best_of}: {team_a} vs {team_b}\n{line}")
    print(f"   {team_a:<26} {t[team_a]:<15} rating {r[team_a]:.1f}")
    print(f"   {team_b:<26} {t[team_b]:<15} rating {r[team_b]:.1f}")
    print(f"   Tier gap g: {state['g']:.1f}")
    print(f"   Winner:     {pick}  ({max(p, 1 - p):.0%} to win the series)")
    print(line)


def cmd_report():
    state, log = load()
    if not state["events"]:
        sys.exit("Nothing learned yet. Run: learner.py learn <csv> --weight <w>")
    print("\n📚 Events learned")
    for e in state["events"]:
        print(f"   {e['event']:<32} weight {e['weight']:<4} {e['series']:>3} series   acc {e['accuracy']:.0%}   "
              f"log loss {e['log_loss']:.3f}   g {e['g_before']:.1f} -> {e['g_after']:.1f}")
    print(f"\n📏 Tier gap g: {state['g']:.1f}   (partner beats an equal-rated OQ team {p_win(0, state['g'], 1):.0%})"
          f"   from {len(log[log['s'] != 0])} partner-vs-OQ series")
    print_power_ranking(state)


def cmd_reset():
    snapshot("reset")
    wipe()
    print("🧹 Reset: learning/state.json and learning/series_log.csv removed (snapshots kept)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Learn the gap between VCT partner and open-qualifier teams.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_learn = sub.add_parser("learn", help="learn one event's CSV from data/events/")
    p_learn.add_argument("csv")
    p_learn.add_argument("--weight", type=float, default=1.0, help="0.5 for off-season events, 1.0 for official VCT")
    p_learn.add_argument("--force", action="store_true", help="re-learn an event: rebuilds everything from scratch")
    p_pred = sub.add_parser("predict", help="chance of A beating B")
    p_pred.add_argument("team_a")
    p_pred.add_argument("team_b")
    p_pred.add_argument("--bo", type=int, choices=[1, 3, 5], default=3)
    sub.add_parser("report", help="what has been learned so far")
    sub.add_parser("reset", help="forget everything (snapshots are kept)")
    args = parser.parse_args()

    if args.cmd == "learn":
        cmd_learn(args.csv, args.weight, args.force)
    elif args.cmd == "predict":
        cmd_predict(args.team_a, args.team_b, args.bo)
    elif args.cmd == "report":
        cmd_report()
    else:
        cmd_reset()
