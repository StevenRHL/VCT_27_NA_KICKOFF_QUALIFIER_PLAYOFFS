import pandas as pd
import random
from itertools import combinations
from collections import Counter

# Work from the project folder and find the helpers in src/ and model_learn/, wherever this is launched from
import os, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "red_bull_home_ground_2026" / "model_learn"))
import learner
from fetch_vlr_event import parse_event
from scrape_vlr import fetch

# The event: Red Bull Home Ground 2026, all of it in one go (vlr.gg/event/3121)
GROUPS = {
    "Group Sage": ["Sentinels", "LOUD", "100 Thieves", "ZETA DIVISION", "Shopify Rebellion Black"],
    "Group Brimstone": ["FNATIC", "G2 Esports", "T1", "ENVY", "YFP"],
}
ROUND = "Full event: groups (Bo3) -> Quarterfinals (Bo1) -> Semifinals (Bo3) -> Grand Final (Bo5)"
EVENT_ID = 3121   # Red Bull Home Ground 2026
EVENT = "Red Bull Home Ground 2026"
OQ_HISTORY = False   # True: open-qualifier teams start from their Elo before the event; False: 1500 (the learner's rule)
RUNS = 100_000   # bracket simulations
SEED = 7

# Every played series on this event (only used to check the guess at the end)
series = parse_event(fetch(f"/event/matches/{EVENT_ID}/?series_id=all", use_cache=False), EVENT)
FIRST_DAY = series["date"].min() if len(series) else pd.Timestamp.today().strftime("%Y-%m-%d")

# Start from what learner.py has learned, but only events that were over before this one began
saved, _ = learner.load()
state, log = learner.new_state(), pd.DataFrame(columns=learner.LOG_COLUMNS)
for e in saved["events"]:
    if pd.read_csv(e["csv"])["date"].max() < FIRST_DAY:
        log = learner.learn_event(state, log, e["csv"], e["weight"])
LEARNED = [e["event"] for e in state["events"]]


def start(team, tier, settings):
    """A new team's first rating: the learner's rule, or its Elo from before the event (OQ_HISTORY)."""
    if OQ_HISTORY and tier == "open_qualifier":
        elo = learner.historical_elo(before=FIRST_DAY).get(team.lower())
        if elo is not None:
            return 1500 + settings["partner_shrink"] * (elo - 1500)
    return learner.start_rating(team, tier, settings)


# Every team's rating before Day 1, frozen for the whole event (blind: nothing from this event is used)
tiers = learner.load_tiers()
TEAMS = [t for teams in GROUPS.values() for t in teams]
for team in TEAMS:
    if team not in state["ratings"]:
        state["tiers"][team] = learner.tier_of(team, tiers)
        state["ratings"][team] = start(team, state["tiers"][team], state["settings"])
R, T = state["ratings"], state["tiers"]


def chance(a, b, best_of):
    """The model: series Elo plus the partner / open-qualifier gap g."""
    p_bo3 = learner.p_win(R[a] - R[b], state["g"], learner.tier_sign(T[a], T[b]))
    return learner.series_chance(p_bo3, best_of)


def play(a, b, best_of, rnd):
    """Winner of one series: the favourite (rnd None) or a random draw from the model's chance."""
    p = chance(a, b, best_of)
    return a if (rnd.random() < p if rnd else p >= 0.5) else b


def group(teams, rnd):
    """Round robin, Bo3. Order: wins, then head-to-head among tied teams, then rating (or a coin flip)."""
    wins, h2h = Counter({t: 0 for t in teams}), {}
    for a, b in combinations(teams, 2):
        winner = play(a, b, 3, rnd)
        wins[winner] += 1
        h2h[frozenset((a, b))] = winner
    def order(t):
        tied = [o for o in teams if o != t and wins[o] == wins[t]]
        return wins[t], sum(h2h[frozenset((t, o))] == t for o in tied), rnd.random() if rnd else R[t]
    return sorted(teams, key=order, reverse=True), wins


def event(rnd=None):
    """Groups -> 2nd vs other group's 3rd (Bo1) -> group winners vs QF winners (Bo3) -> Grand Final (Bo5)."""
    (sage, sage_w), (brim, brim_w) = (group(teams, rnd) for teams in GROUPS.values())
    qf = [(sage[1], brim[2], 1), (brim[1], sage[2], 1)]
    qf = [(a, b, play(a, b, bo, rnd)) for a, b, bo in qf]
    sf = [(brim[0], qf[0][2]), (sage[0], qf[1][2])]
    sf = [(a, b, play(a, b, 3, rnd)) for a, b in sf]
    gf = (sf[0][2], sf[1][2], play(sf[0][2], sf[1][2], 5, rnd))
    return {"Group Sage": (sage, sage_w), "Group Brimstone": (brim, brim_w)}, qf, sf, gf


# Ratings going in
print(f"\n📋 Ratings going in  (learned before: {', '.join(LEARNED) or 'nothing'}, tier gap g {state['g']:.1f})")
for team in sorted(TEAMS, key=R.get, reverse=True):
    print(f"   {team[:24]:<24} {T[team]:<15} rating {R[team]:7.1f}")

# The favourite wins every series
groups, qf, sf, gf = event()
print(f"\n📈 Favourite always wins")
for name, (order, wins) in groups.items():
    print(f"   {name:<16} " + ", ".join(f"{t} {wins[t]}-{4 - wins[t]}" for t in order))
for label, matches in (("Quarterfinal", qf), ("Semifinal", sf), ("Grand Final", [gf])):
    for a, b, winner in matches:
        print(f"   {label:<16} {a} vs {b} -> {winner}")

# Monte Carlo: every series drawn from the model's chance
rnd = random.Random(SEED)
top, semis, finals, titles = Counter(), Counter(), Counter(), Counter()
for _ in range(RUNS):
    g_, q_, s_, f_ = event(rnd)
    for order, _w in g_.values():
        top[order[0]] += 1
    for a, b, _w in s_:
        semis[a] += 1
        semis[b] += 1
    finals[f_[0]] += 1
    finals[f_[1]] += 1
    titles[f_[2]] += 1
print(f"\n🎲 {RUNS:,} simulations")
print(f"   {'team':<24} {'win group':>9} {'semis':>7} {'final':>7} {'title':>7}")
for team in sorted(TEAMS, key=lambda t: -titles[t]):
    print(f"   {team[:24]:<24} {top[team] / RUNS:9.1%} {semis[team] / RUNS:7.1%} "
          f"{finals[team] / RUNS:7.1%} {titles[team] / RUNS:7.1%}")

# If the event is over, check the guess against the real champion (skipped before the Grand Final)
played = series[series["stage"] == "Grand Final"]
if len(played):
    real = played.iloc[0]
    winner = real.team1 if real.score1 > real.score2 else real.team2
    print(f"\n✅ Actual result (VLR)")
    print(f"   {winner} won the event   pick {gf[2]}: {'✔' if winner == gf[2] else '✘'}   "
          f"chance given to {winner}: {titles[winner] / RUNS:.1%}")

# The guess
pick_team = gf[2]
line = "═" * 64
print(f"\n{line}")
print(f"🏆 PREDICTION  {EVENT}")
print(f"   {ROUND}")
print(line)
print(f"   Champion:     {pick_team}  ({titles[pick_team] / RUNS:.0%} to win the event)")
print(f"   Final:        {gf[0]} vs {gf[1]}  ({chance(gf[2], gf[1] if gf[2] == gf[0] else gf[0], 5):.0%} for {pick_team})")
print(line)
