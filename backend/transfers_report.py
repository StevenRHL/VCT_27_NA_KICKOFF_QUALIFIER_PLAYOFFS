import os
import sys
import pathlib

# run from the project folder so data/ and src/ resolve wherever this is launched from
ROOT = pathlib.Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from transfers import career, expected_change, find_moves, player_maps, summary

# Do players get better after changing org? And is leaving Sentinels special (Kyu, Jerrwin)?
FROM_ORG = "Sentinels"
FINALISTS = {"YFP": ["Jerrwin", "toozy", "Notexxd", "moose", "flyuh"],
             "Shopify Rebellion Black": ["Kyu", "NiSMO", "Boni", "zander", "Smoke"]}

maps = pd.read_parquet("data/maps_all.parquet")
feats = pd.read_parquet("data/features_all.parquet")
pm = player_maps(maps, feats)
moves = find_moves(pm)
moves["vs_expected"] = moves["adj_change"] - expected_change(moves)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
fmt = {"raw_change": "{:+.3f}".format, "adj_change": "{:+.3f}".format, "improved_adj": "{:.0%}".format,
       "opp_elo_change": "{:+.0f}".format, "moves": "{:.0f}".format}

print(f"\n🔁 Org moves since 2023: {len(moves)} (each side at least 10 maps; last/first 30 maps compared)")
print("   raw = rating they put up; adj = rating with the opponents' strength taken out\n")
print(summary(moves).to_string(formatters=fmt))

print("\n📶 By tier direction (moving down a tier means weaker opponents, which inflates raw rating)")
print(summary(moves, "direction").to_string(formatters=fmt))

moves["level_before"] = pd.qcut(moves["adj_before"], 3, labels=["low before", "mid before", "high before"])
print("\n📉 By how good they were before the move (regression to the mean)")
print(summary(moves, "level_before").to_string(formatters=fmt))

sen = moves[moves["from_team"].str.contains(FROM_ORG, case=False)]
print(f"\n🔴 Leaving {FROM_ORG}: {len(sen)} moves")
cols = ["player", "from_team", "to_team", "moved", "maps_before", "maps_after", "raw_before", "raw_after",
        "adj_before", "adj_after", "opp_elo_change", "vs_expected"]
print(sen[cols].sort_values("moved").to_string(index=False, float_format="{:.2f}".format))
if len(sen):
    ci = 1.96 * sen["vs_expected"].std(ddof=1) / len(sen) ** 0.5
    print(f"\n   Beat expectations by {sen['vs_expected'].mean():+.3f} ±{ci:.3f} rating on average "
          f"(expected = a typical mover with the same rating before and the same tier direction)")

print("\n🏆 Grand finalists: every stint (a stint = a run of maps for one org; stand-in stints included)")
for team, roster in FINALISTS.items():
    print(f"\n   ── {team} ──")
    for player in roster:
        c = career(pm, player)
        print(f"   {player}")
        print(c.tail(6).to_string(index=False, float_format="{:.2f}".format, formatters={"win_rate": "{:.0%}".format}))
    mine = moves[moves["player"].isin(roster)].sort_values(["player", "moved"])
    if len(mine):
        print("\n   Moves with 10+ maps each side, vs a typical mover:")
        print(mine[["player", "from_team", "to_team", "direction", "raw_before", "raw_after", "vs_expected"]]
              .to_string(index=False, float_format="{:+.2f}".format))
