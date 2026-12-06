import pandas as pd
import numpy as np
from bs4 import BeautifulSoup
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Work from the project folder and find the helpers in src/, wherever this is launched from
import os, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
import features as feature_builder
import player_model
import agents
from backtest import series_prob
from players import canonical
from scrape_vlr import fetch, parse_match, scrape_event, text

# The match: YFP vs Shopify Rebellion Black, Grand Final (vlr.gg/793742)
TEAM_1, TEAM_2 = "YFP", "Shopify Rebellion Black"
MATCH_ID = "793742"
HREF = "/793742/yfp-vs-shopify-rebellion-black-vct-2027-america-kickoff-north-america-qualifier-playoffs-gf"
ROUND = "Grand Final"
EVENT_ID = 3179   # VCT 2027: America Kickoff - North America Qualifier Playoffs

# Load the match page off VLR: date, best of, veto, both rosters
html = fetch(HREF, use_cache=False)
soup = BeautifulSoup(html, "html.parser")
MATCH_DAY = pd.Timestamp(soup.select_one(".match-header-date .moment-tz-convert")["data-utc-ts"][:10])
notes = [text(n) for n in soup.select(".match-header-vs-note")]
BEST_OF = next((int(n[2:]) for n in notes if n.startswith("Bo") and n[2:].isdigit()), 3)
VETO = text(soup.select_one(".match-header-note"))
EVENT = text(soup.select_one(".match-header-event div div")) or "VLR match"
ROSTERS = agents.roster(html)   # {"YFP": [(name, vlr id, slug), ...], "SRB": [...]}

# Load every past map, plus a fresh read of this event, strictly before match day (blind)
maps = pd.read_parquet("data/maps_all.parquet")
maps["match_id"] = maps["match_id"].astype(str)
fresh = scrape_event(EVENT_ID, 2)
if len(fresh):
    fresh["match_id"] = fresh["match_id"].astype(str)
    fresh = fresh[fresh["players"].str.count(r"\|") == 4]
    maps = pd.concat([maps[~maps["match_id"].isin(fresh["match_id"])], fresh[maps.columns]], ignore_index=True)
maps = maps[(maps["date"] < MATCH_DAY) & (maps["match_id"] != MATCH_ID)]
maps = canonical(maps)   # one spelling per player ("Zander" / "zander")

# Map pool for this match (the maps played in 2027 events so far)
played_2027 = maps["tournament"].str.contains("2027", na=False) & ((maps["rounds_won"] + maps["rounds_lost"]) > 0)
POOL = sorted(m for m in maps.loc[played_2027, "map"].unique() if m != "TBD")
map_pool = pd.DataFrame({"Map": POOL})

# Map team names to the tags VLR uses in the veto
team_mapping = {
    "Cloud9": "C9", "QoR": "QOR", "YFP": "YFP", "Oafs": "OAF", "ENVY": "ENVY", "Wildcard": "WC",
    "counterfeit": "FAKE", "Shopify Rebellion Black": "SRB"
}
tag_to_team = {v: k for k, v in team_mapping.items()}

# The variables, each one is "team A minus team B" for a map
FEATURES = [
    "TeamElo", "EloRank", "PlayerModel", "PlayerElo", "PlayerRating", "HeadToHead", "RecentForm",
    "PistolWinRate", "FirstKillShare", "Tier", "MapWinRate", "MapRoundDiff", "MapExperience",
    "PlayerExperience", "PlayerMapRating"
]
RENAME = {
    "elo_k32_diff": "TeamElo",              # team strength from results
    "elo_rank_diff": "EloRank",             # rank among active teams by Elo, 0 = bottom, 1 = top
    "player_model_diff": "PlayerModel",     # player-by-player ML model: predicted ratings of the five
    "player_elo_diff": "PlayerElo",         # the five players' own Elo: follows them between teams
    "player_rating_diff": "PlayerRating",   # starting five's VLR rating (180 days)
    "h2h_wr_diff": "HeadToHead",            # map win rate against this exact opponent, last year
    "form_diff": "RecentForm",              # map win rate weighted to the last 30 days
    "pistol_wr_diff": "PistolWinRate",      # rounds 1 and 13
    "fk_share_diff": "FirstKillShare",      # share of opening duels won
    "tier_diff": "Tier",                    # 1 VCT, 2 Challengers, 3 open qualifier
    "map_wr_diff": "MapWinRate",            # win rate on this map, last year, shrunk to overall
    "map_round_diff_diff": "MapRoundDiff",  # average round difference on this map, shrunk
    "map_experience_diff": "MapExperience", # log(1 + maps played on it last year)
    "player_exp_diff": "PlayerExperience",  # NEW: career maps of the five on every team (credits new rosters)
    "player_map_rating_diff": "PlayerMapRating",  # NEW: the five's own rating on this map, every team
}

# Add one placeholder row per pool map, each team with its latest five, so the variables are worked out
# exactly like for every real map (`won` is a dummy, never read)
rows = []
for team, opp in ((TEAM_1, TEAM_2), (TEAM_2, TEAM_1)):
    last = maps[maps["team"] == team].sort_values(["date", "first_row_id"]).tail(1)
    if last.empty:
        raise ValueError(f"No history for {team}. Check data sources!")
    for map_name in POOL:
        rows.append({**{c: np.nan for c in maps.columns},
                     "match_id": "upcoming", "map": map_name, "team": team, "opp": opp, "date": MATCH_DAY,
                     "tournament": EVENT, "stage": ROUND, "first_row_id": 0, "won": int(team == TEAM_1),
                     "rounds_won": 0, "rounds_lost": 0, "pistol_won": 0, "pistol_played": 0,
                     "first_kills": 0, "first_deaths": 0, "players": last["players"].iloc[0],
                     "player_ratings": "{}", "international": 0, "maps_won_in_series": 0, "tier": 2,
                     "best_of": BEST_OF, "source": "upcoming"})

# Scratch files for this match (overwritten on every run)
MAPS_FILE = f"data/_naqp_{MATCH_ID}_maps.parquet"
FEATURES_FILE = f"data/_naqp_{MATCH_ID}_features.parquet"
PLAYERS_FILE = f"data/_naqp_{MATCH_ID}_player_model.parquet"
pd.concat([maps, pd.DataFrame(rows)], ignore_index=True).to_parquet(MAPS_FILE, index=False)
feature_builder.main(MAPS_FILE, FEATURES_FILE)
player_model.main(MAPS_FILE, FEATURES_FILE, PLAYERS_FILE)

# Merge each map's variables with the player model
data = pd.read_parquet(FEATURES_FILE)
data["match_id"] = data["match_id"].astype(str)
pm = pd.read_parquet(PLAYERS_FILE)
pm["match_id"] = pm["match_id"].astype(str)
for side in ("a", "b"):
    data = data.merge(pm.rename(columns={"team": f"team_{side}", "player_model": f"player_model_{side}",
                                         "player_predictions": f"player_predictions_{side}"}),
                      on=["match_id", "map", f"team_{side}"], how="left")
data["player_model_diff"] = data["player_model_a"] - data["player_model_b"]
raw_feats = data.copy()   # original column names, for the team context section below
data = data.rename(columns=RENAME)
data = data[data["date"] >= "2023-06-01"]
data["Tier"] = data["Tier"].astype(float)
upcoming = data[data["match_id"] == "upcoming"].set_index("map")
history = data[data["match_id"] != "upcoming"].dropna(subset=FEATURES)

# Each map is added twice (A vs B and B vs A) so team order can't matter
flipped = history.assign(**{f: -history[f] for f in FEATURES}, a_won=1 - history["a_won"])
X = pd.concat([history, flipped])[FEATURES]
y = pd.concat([history, flipped])["a_won"]

if X.shape[0] == 0:
    raise ValueError("Dataset is empty after preprocessing. Check data sources!")

# Train Logistic Regression on every map before match day
model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, fit_intercept=False))
model.fit(X, y)

# Predict each map in the pool
def p_team1(row):
    x = row[FEATURES].to_frame().T.astype(float)
    p = (model.predict_proba(x)[0, 1] + 1 - model.predict_proba(-x)[0, 1]) / 2
    return p if row["team_a"] == TEAM_1 else 1 - p


map_pool[TEAM_1] = [p_team1(upcoming.loc[m]) for m in POOL]
map_pool[TEAM_2] = 1 - map_pool[TEAM_1]
P = dict(zip(map_pool["Map"], map_pool[TEAM_1]))

# Veto: VLR's posted veto says who bans first; each team bans its worst map and picks its best
steps, decider = [], None
for part in [s.strip() for s in VETO.split(";") if s.strip()]:
    words = part.split()
    if len(words) == 3 and words[1] in ("ban", "pick"):
        steps.append(tuple(words))
    elif part.endswith("remains"):
        decider = part.split()[0]
first = TEAM_2 if steps and steps[0][0] == team_mapping.get(TEAM_2) else TEAM_1
second = TEAM_2 if first == TEAM_1 else TEAM_1
good = {TEAM_1: lambda m: P[m], TEAM_2: lambda m: 1 - P[m]}
order = {3: ["ban", "ban", "pick", "pick", "ban", "ban"], 5: ["ban", "ban", "pick", "pick", "pick", "pick"]}
left, veto, played_maps = list(POOL), [], []
for i, action in enumerate(order.get(BEST_OF, ["ban"] * 6)):
    team = first if i % 2 == 0 else second
    m = (max if action == "pick" else min)(left, key=good[team])
    left.remove(m)
    veto.append(f"{team} {action} {m}")
    if action == "pick":
        played_maps.append(m)
played_maps += left[:1]
p_series = series_prob([P[m] for m in played_maps], BEST_OF // 2 + 1)
pick_team = TEAM_1 if p_series >= 0.5 else TEAM_2

# Each player's predicted rating (player model)
sign = 1 if upcoming["team_a"].iloc[0] == TEAM_1 else -1
a_side, b_side = ("a", "b") if sign == 1 else ("b", "a")
row = upcoming.iloc[0]
print("\n👤 Predicted rating per player")
for team, side in ((TEAM_1, a_side), (TEAM_2, b_side)):
    # stored as text like {"FireBallOps": 1.14, "nightz": 1.08, ...}
    players = {}
    for item in row[f"player_predictions_{side}"].strip("{}").split(", "):
        if item:
            name, rating = item.rsplit(": ", 1)
            players[name.strip('"').encode().decode("unicode_escape")] = float(rating)
    print(f"   {team[:24]:<24} " + "  ".join(f"{n} {r:.2f}" for n, r in sorted(players.items(), key=lambda x: -x[1])))

# Team context: opponent-adjusted numbers (shown, not in the model: they didn't improve its predictions)
up = raw_feats[raw_feats["match_id"] == "upcoming"].iloc[0]
print("\n📋 Team context going in")
context = {"Team Elo": "elo_k32", "Opponent-adjusted win rate (wins above Elo's expectation, last year)": "adj_wr",
           "Players' career maps (avg, log)": "player_exp", "Players' share of last-year maps at tier 1": "player_t1_share",
           "Players' rating, opponent strength taken out": "player_adj_rating"}
for label, col in context.items():
    vals = {up[f"team_{s}"]: up[f"{col}_{s}"] for s in ("a", "b")}
    print(f"   {label:<72} {TEAM_1} {vals[TEAM_1]:.3f}   {TEAM_2} {vals[TEAM_2]:.3f}")

# Agents: last year of each player's maps from their VLR match history (before match day)
games = agents.history(ROSTERS, MATCH_DAY - pd.Timedelta(days=365), MATCH_DAY)
games["roster"] = games["roster"].map(lambda t: tag_to_team.get(t, t))
print("\n🧪 Most-played agents (last year, every team): maps, share, rating, win rate")
for (team, player), g in agents.top_agents(games).groupby(["roster", "player"], sort=False):
    print(f"   {team[:24]:<24} {player:<9} " + "   ".join(
        f"{r.agent} {r.maps} ({r.share:.0%}) {r.rating:.2f} {r.win_rate:.0%}" for r in g.itertuples()))

# If the match has been played, check the guess against the real result (skipped before the match)
played = parse_match(html, MATCH_ID, EVENT, 2)
if len(played):
    played = played[played["map"].isin(POOL) & ((played["rounds_won"] + played["rounds_lost"]) > 0)]
results = {}
if len(played):
    print(f"\n✅ Actual result (VLR)\n   Real veto: {VETO}")
    real_maps = [m for m in [m for _, a, m in steps if a == "pick"] + [decider] if m in P]
    if real_maps:
        p_real = series_prob([P[m] for m in real_maps], BEST_OF // 2 + 1)
        print(f"   Model on the real maps: {TEAM_1} {p_real:.0%} / {TEAM_2} {1 - p_real:.0%}")
    for m, g in played.groupby("map", sort=False):
        t1 = g[g["team"] == TEAM_1].iloc[0]
        results[m] = int(t1["won"])
        ok = (P[m] >= 0.5) == bool(t1["won"])
        print(f"   {m:<9} {TEAM_1} {int(t1['rounds_won'])}-{int(t1['rounds_lost'])} {TEAM_2}   "
              f"model {TEAM_1} {P[m]:.0%}  {'✔' if ok else '✘'}")
    right = sum((P[m] >= 0.5) == bool(w) for m, w in results.items())
    wins1 = sum(results.values())
    print(f"\n🔍 Maps right: {right}/{len(results)}", end="")
    if max(wins1, len(results) - wins1) == BEST_OF // 2 + 1:
        winner = TEAM_1 if wins1 > len(results) - wins1 else TEAM_2
        print(f";  series winner {winner}: pick {'✔' if winner == pick_team else '✘'}")
    else:
        print(";  series not finished")

# Feature importance (size of each standardised coefficient)
print("\n📊 What the model leans on:")
print(pd.Series(np.abs(model[-1].coef_[0]), index=FEATURES).sort_values(ascending=False).round(3).to_string())

# Chance of each final score, playing the predicted maps in order
need = BEST_OF // 2 + 1
scores, states = {}, {(0, 0): 1.0}
for m in played_maps:
    nxt = {}
    for (a, b), w in states.items():
        for (na, nb), pr in (((a + 1, b), P[m]), ((a, b + 1), 1 - P[m])):
            if need in (na, nb):
                scores[(na, nb)] = scores.get((na, nb), 0) + w * pr
            else:
                nxt[(na, nb)] = nxt.get((na, nb), 0) + w * pr
    states = nxt
likely = sorted(scores.items(), key=lambda kv: -kv[1])

def score_text(a, b):
    return f"{TEAM_1} {a}-{b}" if a > b else f"{TEAM_2} {b}-{a}"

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
