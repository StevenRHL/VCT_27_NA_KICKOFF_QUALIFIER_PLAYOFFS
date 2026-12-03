import os
import sys
import pathlib

# run from the project folder so data/, src/ and predictions/ resolve wherever this is launched from
ROOT = pathlib.Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, log_loss
import matplotlib.pyplot as plt

# load every VCT map played from LOCK//IN 2023 up to the start of Masters Santiago
history = pd.read_parquet("data/features.parquet")
history = history[(history["date"] >= "2023-06-01") & (history["date"] < "2026-03-06")]

# the six variables, each one is "team A minus team B" for a map
FEATURES = [
    "TeamElo", "FullBuyWinRate", "FirstKillShare", "PistolWinRate", "RecentForm", "PlayerRating"
]
history = history.rename(columns={
    "elo_k16_diff": "TeamElo",              # overall team strength, built up map by map
    "fullbuy_wr_diff": "FullBuyWinRate",    # gun rounds where both teams full-buy: pure aim and teamplay, no eco luck
    "fk_share_diff": "FirstKillShare",      # opening duels won: win it and you play the round 5v4, lose it and you're 4v5
    "pistol_wr_diff": "PistolWinRate",      # pistol rounds: winning one usually swings the next 2-3 rounds
    "form_diff": "RecentForm",              # how the team is playing right now, weighted to the last 30 days
    "player_rating_diff": "PlayerRating",   # the starting five's VLR rating, wherever they played
})
history["FullBuyWinRate"] = history["FullBuyWinRate"].fillna(0)

# team Elo going into the playoffs (from team_stats.py)
team_elo = {
    "All Gamers": 1513.2, "BBL Esports": 1565.0, "FURIA": 1474.8, "G2 Esports": 1660.3,
    "Gentle Mates": 1548.8, "NRG": 1622.5, "Nongshim RedForce": 1555.1, "Paper Rex": 1639.2
}

# full-buy round win rate, last 180 days (from team_stats.py): who wins the even gun fights
full_buy_win_rate = {
    "All Gamers": 0.500, "BBL Esports": 0.542, "FURIA": 0.512, "G2 Esports": 0.553,
    "Gentle Mates": 0.556, "NRG": 0.558, "Nongshim RedForce": 0.545, "Paper Rex": 0.523
}

# share of opening duels won, last 180 days: the first kill puts you 5v4, losing it leaves you 4v5
first_kill_share = {
    "All Gamers": 0.528, "BBL Esports": 0.519, "FURIA": 0.530, "G2 Esports": 0.513,
    "Gentle Mates": 0.510, "NRG": 0.503, "Nongshim RedForce": 0.526, "Paper Rex": 0.493
}

# pistol round win rate, last 180 days
pistol_win_rate = {
    "All Gamers": 0.471, "BBL Esports": 0.500, "FURIA": 0.639, "G2 Esports": 0.500,
    "Gentle Mates": 0.580, "NRG": 0.511, "Nongshim RedForce": 0.647, "Paper Rex": 0.533
}

# recent form: map win rate weighted toward the last 30 days (Kickoff + Swiss stage)
recent_form = {
    "All Gamers": 0.663, "BBL Esports": 0.662, "FURIA": 0.622, "G2 Esports": 0.707,
    "Gentle Mates": 0.706, "NRG": 0.641, "Nongshim RedForce": 0.666, "Paper Rex": 0.652
}

# average VLR rating of each team's starting five, last 180 days
player_rating = {
    "All Gamers": 1.039, "BBL Esports": 1.014, "FURIA": 1.014, "G2 Esports": 1.036,
    "Gentle Mates": 1.059, "NRG": 1.054, "Nongshim RedForce": 1.055, "Paper Rex": 1.024
}

# Valorant has no weather: everyone plays the same patch on the same LAN, so it's left out

teams = pd.DataFrame({"Team": list(team_elo)})
teams["TeamElo"] = teams["Team"].map(team_elo)
teams["FullBuyWinRate"] = teams["Team"].map(full_buy_win_rate)
teams["FirstKillShare"] = teams["Team"].map(first_kill_share)
teams["PistolWinRate"] = teams["Team"].map(pistol_win_rate)
teams["RecentForm"] = teams["Team"].map(recent_form)
teams["PlayerRating"] = teams["Team"].map(player_rating)
teams = teams.set_index("Team")

# each map is added twice (A vs B and B vs A) so team order can't matter
flipped = history.copy()
flipped[FEATURES] = -flipped[FEATURES]
flipped["a_won"] = 1 - flipped["a_won"]
data = pd.concat([history, flipped])

# train-test split by date: test on 2026 Kickoff + Swiss stage, never seen in training
train = data[data["date"] < "2026-01-01"]
test = history[history["date"] >= "2026-01-01"]

model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, fit_intercept=False))
model.fit(train[FEATURES], train["a_won"])
test_prob = model.predict_proba(test[FEATURES])[:, 1]
print(f"Model accuracy on 2026 maps it never saw: {accuracy_score(test['a_won'], test_prob > 0.5):.1%}")
print(f"Model Error (log loss): {log_loss(test['a_won'], test_prob):.3f}  (coin flip = 0.693)")

# retrain on everything before the playoffs
model.fit(data[FEATURES], data["a_won"])


def map_win_prob(team_a, team_b):
    diff = (teams.loc[[team_a], FEATURES].values - teams.loc[[team_b], FEATURES].values)
    p = model.predict_proba(pd.DataFrame(diff, columns=FEATURES))[0, 1]
    q = model.predict_proba(pd.DataFrame(-diff, columns=FEATURES))[0, 1]
    return (p + 1 - q) / 2


def series_win_prob(team_a, team_b, best_of):
    p = map_probs[(team_a, team_b)]
    if best_of == 3:
        return p**2 * (3 - 2 * p)
    return p**3 * (10 - 15 * p + 6 * p**2)  # best of 5


# work out every possible matchup once, so the simulation is fast
map_probs = {(a, b): map_win_prob(a, b) for a in teams.index for b in teams.index if a != b}


def play(team_a, team_b, best_of, rng):
    if rng.random() < series_win_prob(team_a, team_b, best_of):
        return team_a, team_b
    return team_b, team_a


# playoff bracket seeded from the Swiss stage results
upper_quarterfinals = [
    ("FURIA", "Paper Rex"), ("Gentle Mates", "Nongshim RedForce"),
    ("All Gamers", "G2 Esports"), ("BBL Esports", "NRG"),
]


def simulate_playoffs(rng):
    w, l = zip(*[play(a, b, 3, rng) for a, b in upper_quarterfinals])
    lower1_a, _ = play(l[3], l[0], 3, rng)
    lower1_b, _ = play(l[2], l[1], 3, rng)
    upper_sf1, upper_sf1_loser = play(w[3], w[0], 3, rng)
    upper_sf2, upper_sf2_loser = play(w[2], w[1], 3, rng)
    lower2_a, _ = play(lower1_a, upper_sf2_loser, 3, rng)
    lower2_b, _ = play(lower1_b, upper_sf1_loser, 3, rng)
    lower3, _ = play(lower2_a, lower2_b, 3, rng)
    upper_final, upper_final_loser = play(upper_sf1, upper_sf2, 3, rng)
    lower_final, third = play(upper_final_loser, lower3, 5, rng)
    champion, runner_up = play(upper_final, lower_final, 5, rng)
    return champion, runner_up, third


# run the playoffs 10,000 times
rng = np.random.default_rng(37)
results = [simulate_playoffs(rng) for _ in range(10_000)]
teams["ChampionChance"] = [sum(r[0] == t for r in results) / len(results) for t in teams.index]
teams["Top3Chance"] = [sum(t in r for r in results) / len(results) for t in teams.index]

final_results = teams.sort_values("ChampionChance", ascending=False).reset_index()
print("\n🏆 Predicted Valorant Masters Santiago 2026 Champion 🏆\n")
print(final_results[["Team", "ChampionChance", "Top3Chance"]].to_string(index=False, formatters={
    "ChampionChance": "{:.1%}".format, "Top3Chance": "{:.1%}".format}))

# head-to-head for every upper quarterfinal
print("\n⚔️ Upper Quarterfinals ⚔️")
for a, b in upper_quarterfinals:
    p = series_win_prob(a, b, 3)
    pick, chance = (a, p) if p >= 0.5 else (b, 1 - p)
    print(f"{a} vs {b}: {pick} ({chance:.0%})")

# plot effect of full-buy win rate on title chances
plt.figure(figsize=(12, 8))
plt.scatter(final_results["FullBuyWinRate"], final_results["ChampionChance"])
for i, team in enumerate(final_results["Team"]):
    plt.annotate(team, (final_results["FullBuyWinRate"].iloc[i], final_results["ChampionChance"].iloc[i]),
                 xytext=(5, 5), textcoords="offset points")
plt.xlabel("full-buy round win rate")
plt.ylabel("chance to win the event")
plt.title("effect of full-buy win rate on predicted title chances")
plt.tight_layout()
plt.show()

# plot feature importance (size of each standardised coefficient)
feature_importance = np.abs(model[-1].coef_[0])
plt.figure(figsize=(8, 5))
plt.barh(FEATURES, feature_importance, color="skyblue")
plt.xlabel("Importance")
plt.title("Feature Importance in Map Win Prediction")
plt.tight_layout()
plt.show()

# top 3
print("\n🏆 Predicted in the Top 3 🏆")
print(f"🥇 P1: {final_results.loc[0, 'Team']}")
print(f"🥈 P2: {final_results.loc[1, 'Team']}")
print(f"🥉 P3: {final_results.loc[2, 'Team']}")
print("\nActual: 🥇 Nongshim RedForce  🥈 Paper Rex  🥉 NRG")
