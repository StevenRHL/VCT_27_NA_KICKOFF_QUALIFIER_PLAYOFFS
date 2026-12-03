# prints each playoff team's variables used in prediction1.py
# every number only uses maps played BEFORE the date you pick
import os
import sys
import pathlib

# run from the project folder so data/, src/ and predictions/ resolve wherever this is launched from
ROOT = pathlib.Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

EVENT = "Valorant Masters Santiago 2026"

features = pd.read_parquet("data/features.parquet")
event_maps = features[(features["tournament"] == EVENT) & (features["stage"].str.startswith("Playoffs"))]
event_maps = event_maps.sort_values(["date", "first_row_id"])

variables = {
    "elo_k16": "team_elo",
    "fullbuy_wr": "full_buy_win_rate",
    "fk_share": "first_kill_share",
    "pistol_wr": "pistol_win_rate",
    "form": "recent_form",
    "player_rating": "player_rating",
}

teams = sorted(set(event_maps["team_a"]) | set(event_maps["team_b"]))
for column, name in variables.items():
    values = {}
    for team in teams:
        row = event_maps[(event_maps["team_a"] == team) | (event_maps["team_b"] == team)].iloc[0]
        side = "a" if row["team_a"] == team else "b"
        values[team] = round(float(row[f"{column}_{side}"]), 1 if column == "elo_k16" else 3)
    print(f"{name} = {values}\n")
