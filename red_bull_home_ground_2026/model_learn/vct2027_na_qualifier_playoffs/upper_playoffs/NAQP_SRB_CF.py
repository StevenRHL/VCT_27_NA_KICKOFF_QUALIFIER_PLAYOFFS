import pandas as pd
from bs4 import BeautifulSoup
from math import comb

# Work from the project folder and find the helpers in src/ and model_learn/, wherever this is launched from
import os, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[4]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "red_bull_home_ground_2026" / "model_learn"))
import learner
from fetch_vlr_event import parse_event
from scrape_vlr import fetch, text

# The match: Shopify Rebellion Black vs counterfeit, Upper Quarterfinals (vlr.gg/793738)
TEAM_1, TEAM_2 = "Shopify Rebellion Black", "counterfeit"
MATCH_ID = "793738"
HREF = "/793738/shopify-rebellion-black-vs-counterfeit-vct-2027-america-kickoff-north-america-qualifier-playoffs-ubqf"
ROUND = "Upper Quarterfinals"
EVENT_ID = 3179   # VCT 2027: America Kickoff - North America Qualifier Playoffs
EVENT = "VCT 2027 NA Qualifier Playoffs"
EVENT_WEIGHT = 1.0   # 1.0 official VCT, 0.5 off-season (as in learner.py learn --weight)
OQ_HISTORY = True   # True: open-qualifier teams start from their Elo before the event; False: 1500 (the learner's rule)

# Load the match page off VLR: date and best of
html = fetch(HREF, use_cache=False)
soup = BeautifulSoup(html, "html.parser")
MATCH_DAY = soup.select_one(".match-header-date .moment-tz-convert")["data-utc-ts"][:10]
notes = [text(n) for n in soup.select(".match-header-vs-note")]
BEST_OF = next((int(n[2:]) for n in notes if n.startswith("Bo") and n[2:].isdigit()), 3)

# Every played series on this event, and the ones strictly before match day (blind)
series = parse_event(fetch(f"/event/matches/{EVENT_ID}/?series_id=all", use_cache=False), EVENT)
before = series[series["date"] < MATCH_DAY]
FIRST_DAY = series["date"].min() if len(series) else MATCH_DAY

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


# Play every earlier series of this event: predict, then update (in memory, nothing is saved)
if len(before):
    log = learner.learn_event(state, log, before, EVENT_WEIGHT, start=start)
tiers = learner.load_tiers()
for team in (TEAM_1, TEAM_2):
    if team not in state["ratings"]:
        state["tiers"][team] = learner.tier_of(team, tiers)
        state["ratings"][team] = start(team, state["tiers"][team], state["settings"])

# The model: series Elo plus the partner / open-qualifier gap g
r1, r2 = state["ratings"][TEAM_1], state["ratings"][TEAM_2]
t1, t2 = state["tiers"][TEAM_1], state["tiers"][TEAM_2]
p_bo3 = learner.p_win(r1 - r2, state["g"], learner.tier_sign(t1, t2))
p_series = learner.series_chance(p_bo3, BEST_OF)
q = learner.bo3_to_map(p_bo3)   # single-map chance
pick_team = TEAM_1 if p_series >= 0.5 else TEAM_2

# Ratings going in, and each team's run on this event so far
print(f"\n📋 Ratings going in  (learned before: {', '.join(LEARNED) or 'nothing'}, tier gap g {state['g']:.1f})")
event_log = log[log["event"] == EVENT]
for team, tier, rating in ((TEAM_1, t1, r1), (TEAM_2, t2, r2)):
    games = event_log[(event_log["team1"] == team) | (event_log["team2"] == team)]
    wins = int(sum((g.team1 == team) == (g.result == 1) for g in games.itertuples()))
    print(f"   {team[:24]:<24} {tier:<15} rating {rating:7.1f}   this event {wins}-{len(games) - wins}")

# Chance of each final score from the single-map chance
need = BEST_OF // 2 + 1
scores = {}
for k in range(need):
    scores[(need, k)] = comb(need - 1 + k, k) * q ** need * (1 - q) ** k
    scores[(k, need)] = comb(need - 1 + k, k) * (1 - q) ** need * q ** k
likely = sorted(scores.items(), key=lambda kv: -kv[1])

def score_text(a, b):
    return f"{TEAM_1} {a}-{b}" if a > b else f"{TEAM_2} {b}-{a}"

# If the match has been played, check the guess against the real result (skipped before the match)
played = series[series["match_url"].str.contains(f"/{MATCH_ID}/")]
if len(played):
    real = played.iloc[0]
    s1, s2 = (real.score1, real.score2) if real.team1 == TEAM_1 else (real.score2, real.score1)
    winner = TEAM_1 if s1 > s2 else TEAM_2
    print(f"\n✅ Actual result (VLR)")
    print(f"   {score_text(s1, s2)}   pick {pick_team}: {'✔' if winner == pick_team else '✘'}   "
          f"chance given to {winner}: {p_series if winner == TEAM_1 else 1 - p_series:.0%}")

# The guess
win_p = max(p_series, 1 - p_series)
loser = TEAM_2 if pick_team == TEAM_1 else TEAM_1
line = "═" * 64
print(f"\n{line}")
print(f"🏆 PREDICTION  {ROUND}, Bo{BEST_OF}: {TEAM_1} vs {TEAM_2}")
print(line)
print(f"   Winner:       {pick_team}  ({win_p:.0%} to win the series, {loser} {1 - win_p:.0%})")
# the winner's most likely score, so the two lines always agree
(a, b), p_score = next(((a, b), p) for (a, b), p in likely if (a > b) == (pick_team == TEAM_1))
print(f"   Score:        {score_text(a, b)}  (most likely, {p_score:.0%})")
print(line)
