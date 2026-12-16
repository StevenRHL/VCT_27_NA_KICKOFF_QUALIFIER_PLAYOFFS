import os
import sys
import pathlib

# run from the project folder so data/, src/ and predictions/ resolve wherever this is launched from
ROOT = pathlib.Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import json
import datetime as dt
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, log_loss

import features as feature_builder
import player_model
from backtest import series_prob
from scrape_vlr import event_matches, fetch, match_best_of

# VCT 2027: Americas Kickoff - North America Qualifier Playoffs (vlr.gg/event/3179)
EVENT_ID = 3179
EVENT = "VCT 2027: America Kickoff - North America Qualifier Playoffs"
PLAYOFFS_START = "2026-11-20"   # first day of this event: the model never trains on it
LOG = pathlib.Path("predictions/na_qualifier_playoffs.csv")

# Load the event off VLR: finished matches are the test, upcoming ones get picks
matches = pd.DataFrame(event_matches(EVENT_ID))
upcoming = matches[(matches["status"] != "Completed") & (matches["team1"] != "TBD") & (matches["team2"] != "TBD")]
finished = matches[matches["status"] == "Completed"]

# Upcoming matches (like this weekend's qualifying times in the F1 version)
matchups = pd.DataFrame({
    "MatchID": upcoming["match_id"].astype(str).values,
    "Round": upcoming["series"].values,
    "Team1": upcoming["team1"].values,
    "Team2": upcoming["team2"].values,
    "BestOf": [match_best_of(fetch(h, use_cache=False)) for h in upcoming["href"]],
})

# The variables, each one is "team A minus team B" for a map
# Event-based: each event is its own unit (src/event_rating.py). In the backtest (src/backtest.py) this set
# with logistic regression beat the old year/day-window set and XGBoost on 2026 series log loss. Adding the
# Glicko-2 rating (round share as the score, with uncertainty) took 2026 series log loss from 0.646 to 0.613.
FEATURES = [
    "TeamElo", "EloAtEventStart", "EloRank", "PlayerModel", "PlayerElo", "PlayerRating", "HeadToHead",
    "EventForm", "LastEventsWinRate", "LastEventsVsExpected", "PistolWinRate", "FirstKillShare",
    "MapWinRate", "Tier", "GlickoWinLogit", "GlickoRD",
]
RENAME = {
    "event_elo_diff": "TeamElo",                   # event Elo: carries per event, bigger events count more
    "event_start_elo_diff": "EloAtEventStart",     # event Elo going into this event
    "player_elo_diff": "PlayerElo",                # the five players' own Elo: follows them between teams
    "player_rating_ev_diff": "PlayerRating",       # starting five's VLR rating over their last 2 events
    "in_event_form_diff": "EventForm",             # map win rate so far in this event
    "last_events_wr_diff": "LastEventsWinRate",    # map win rate over the last 3 events
    "last_events_adj_diff": "LastEventsVsExpected",  # results minus what event Elo expected, last 3 events
    "pistol_wr_ev_diff": "PistolWinRate",          # rounds 1 and 13, last 2 events
    "fk_share_ev_diff": "FirstKillShare",          # share of opening duels won, last 2 events
    "map_wr_ev_diff": "MapWinRate",                # win rate on this map, last 4 events
    "tier_diff": "Tier",                           # 1 VCT, 2 Challengers, 3 open qualifier
    "elo_rank_diff": "EloRank",                    # rank among active teams by Elo, 0 = bottom, 1 = top
    "h2h_wr_diff": "HeadToHead",                   # map win rate against this exact opponent, last year
    "player_model_diff": "PlayerModel",            # player-by-player ML model: predicted ratings of the five
    "glicko_logit_diff": "GlickoWinLogit",         # Glicko-2 win chance (as a logit), from round shares
    "glicko_phi_diff": "GlickoRD",                 # how unsure each team's Glicko rating is (RD gap)
}

# Load every past map; upcoming matches go in as placeholder maps dated today with each team's latest five,
# so features.py works out their numbers exactly like it does for every real map
maps = pd.read_parquet("data/maps_all.parquet")
today = pd.Timestamp(dt.date.today())
placeholders = []
for m in matchups.itertuples():
    for team, opp in ((m.Team1, m.Team2), (m.Team2, m.Team1)):
        last = maps[maps["team"] == team].sort_values("date").tail(1)
        if last.empty:
            print(f"no history for {team}, it gets open-qualifier priors")
        placeholders.append({
            "match_id": f"upcoming{m.MatchID}", "map": "Unknown", "team": team, "date": today,
            "tournament": EVENT, "stage": m.Round, "first_row_id": 0, "won": int(team == m.Team1),
            "rounds_won": 0, "rounds_lost": 0, "pistol_won": 0, "pistol_played": 0,
            "first_kills": 0, "first_deaths": 0, "avg_rating": np.nan,
            "players": last["players"].iloc[0] if len(last) else f"{team}_p1|{team}_p2|{team}_p3|{team}_p4|{team}_p5",
            "player_ratings": "{}", "opp": opp, "fullbuy_won": np.nan, "fullbuy_played": np.nan,
            "international": 0, "maps_won_in_series": 0,
            "tier": int(last["tier"].iloc[0]) if len(last) else 3, "best_of": 3, "source": "upcoming",
        })
tmp = pathlib.Path("data/_maps_with_upcoming.parquet")
pd.concat([maps, pd.DataFrame(placeholders)], ignore_index=True).to_parquet(tmp, index=False)
feature_builder.main(str(tmp), "data/features_all.parquet")
player_model.main(str(tmp), "data/features_all.parquet", "data/player_model.parquet")
tmp.unlink()

# Merge each map's variables with the player model
data = pd.read_parquet("data/features_all.parquet")
data["match_id"] = data["match_id"].astype(str)
pm = pd.read_parquet("data/player_model.parquet")
for side in ("a", "b"):
    data = data.merge(pm.rename(columns={"team": f"team_{side}", "player_model": f"player_model_{side}",
                                         "player_predictions": f"player_predictions_{side}"}),
                      on=["match_id", "map", f"team_{side}"], how="left")
data["player_model_diff"] = data["player_model_a"] - data["player_model_b"]
data = data.rename(columns=RENAME)
data = data[data["date"] >= "2023-06-01"]
data["Tier"] = data["Tier"].astype(float)
to_predict = data[data["match_id"].str.startswith("upcoming")].drop_duplicates("match_id")
history = data[~data["match_id"].str.startswith("upcoming")]

# Merge matchups with their variables
to_predict = to_predict.assign(MatchID=to_predict["match_id"].str.removeprefix("upcoming"))
merged_data = matchups.merge(to_predict, on="MatchID", how="inner")

# Each map is added twice (A vs B and B vs A) so team order can't matter
def both_ways(df):
    flipped = df.copy()
    flipped[FEATURES] = -flipped[FEATURES]
    flipped["a_won"] = 1 - flipped["a_won"]
    return pd.concat([df, flipped])


def map_prob(model, df, cols=FEATURES):
    return (model.predict_proba(df[cols])[:, 1] + 1 - model.predict_proba(-df[cols])[:, 1]) / 2


# Train-test split by date: train before the playoffs, test on this event's finished maps
# (not a random train_test_split, which would train on maps played after the ones it tests)
train = both_ways(history[history["date"] < PLAYOFFS_START])
test = history[history["match_id"].isin(finished["match_id"].astype(str))]
X_train, y_train = train[FEATURES], train["a_won"]

if X_train.shape[0] == 0:
    raise ValueError("Dataset is empty after preprocessing. Check data sources!")

# Train Logistic Regression (and an Elo-only model to compare against)
model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, fit_intercept=False))
model.fit(X_train, y_train)
elo_only = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, fit_intercept=False))
elo_only.fit(train[["TeamElo"]], y_train)

# Evaluate Model on maps it never saw
if len(test):
    y_test, y_pred, y_elo = test["a_won"], map_prob(model, test), map_prob(elo_only, test, ["TeamElo"])
    print(f"\n🔍 Model on this event's {len(test)} finished maps: accuracy {accuracy_score(y_test, y_pred > 0.5):.1%}, "
          f"log loss {log_loss(y_test, y_pred, labels=[0, 1]):.3f}")
    print(f"   Elo only: accuracy {accuracy_score(y_test, y_elo > 0.5):.1%}, "
          f"log loss {log_loss(y_test, y_elo, labels=[0, 1]):.3f}  (coin flip = 0.693)")
    series = test.assign(p=y_pred).groupby("match_id").agg(
        p=("p", "mean"), a=("a_series_maps", "first"), b=("b_series_maps", "first"))
    series["p_series"] = [series_prob([p] * 3, 2) for p in series["p"]]
    print(f"   Series picked right: {((series['p_series'] > 0.5) == (series['a'] > series['b'])).mean():.1%} "
          f"of {len(series)}")

# Retrain on everything up to today
both = both_ways(history)
model.fit(both[FEATURES], both["a_won"])

# Predict the upcoming matches
merged_data["MapWinChance"] = map_prob(model, merged_data) if len(merged_data) else []
merged_data["SeriesWinChance"] = [series_prob([p] * b, b // 2 + 1)
                                  for p, b in zip(merged_data["MapWinChance"], merged_data["BestOf"])]
merged_data["Pick"] = np.where(merged_data["SeriesWinChance"] >= 0.5, merged_data["team_a"], merged_data["team_b"])
merged_data["Chance"] = np.maximum(merged_data["SeriesWinChance"], 1 - merged_data["SeriesWinChance"])

# Rank matches by how sure the model is
merged_data = merged_data.sort_values(by="Chance", ascending=False)

# Print final predictions
print(f"\n🎯 Predicted {EVENT} Picks 🎯\n")
if len(merged_data):
    print(merged_data[["Round", "Team1", "Team2", "BestOf", "Pick", "Chance"]].to_string(
        index=False, formatters={"Chance": "{:.0%}".format}))
else:
    print("no upcoming matches with both teams known")

# Each player's predicted rating and head-to-head
for row in merged_data.itertuples():
    print(f"\n👤 {row.Team1} vs {row.Team2}")
    for side in ("a", "b"):
        players = json.loads(getattr(row, f"player_predictions_{side}"))
        print(f"   {getattr(row, f'team_{side}'):<24} rank {getattr(row, f'elo_rank_{side}'):.2f}  "
              + "  ".join(f"{p} {r:.2f}" for p, r in sorted(players.items(), key=lambda x: -x[1])))
    if row.h2h_maps:
        print(f"   head-to-head last year: {row.team_a} won {row.h2h_wr_a:.0%} (shrunk) of {int(row.h2h_maps)} maps")
    if min(row.known_players_a, row.known_players_b) < 0.6:
        print("   ⚠️ little history on one roster")

# Log every pick so it can be scored once the match is played
if len(merged_data):
    LOG.parent.mkdir(exist_ok=True)
    pd.DataFrame({"predicted_at": dt.datetime.now().isoformat(timespec="minutes"),
                  "match_id": merged_data["MatchID"], "round": merged_data["Round"],
                  "team_a": merged_data["team_a"], "team_b": merged_data["team_b"],
                  "best_of": merged_data["BestOf"], "p_team_a": merged_data["SeriesWinChance"].round(4),
                  "pick": merged_data["Pick"]}).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)

# Score earlier picks against results that are in now
if LOG.exists():
    log = pd.read_csv(LOG, dtype={"match_id": str}).drop_duplicates("match_id", keep="last")
    res = finished.assign(match_id=finished["match_id"].astype(str)).set_index("match_id")
    log = log[log["match_id"].isin(res.index)].copy()
    if len(log):
        winner = [res.loc[i, "team1"] if res.loc[i, "score1"] > res.loc[i, "score2"] else res.loc[i, "team2"]
                  for i in log["match_id"]]
        print(f"\n✅ Picks so far: {(log['pick'].values == np.array(winner)).sum()}/{len(log)} right")

# Feature importance (size of each standardised coefficient)
print("\n📊 What the model leans on:")
print(pd.Series(np.abs(model[-1].coef_[0]), index=FEATURES).sort_values(ascending=False).round(3).to_string())
