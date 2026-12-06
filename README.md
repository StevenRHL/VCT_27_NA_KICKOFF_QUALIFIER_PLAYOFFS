# VCT 2027 NA Kickoff Qualifier Playoffs Predictions

If this helped you, star the repo — it helps more people find it. Will be updating throughout the playoffs too ;)

## Scripts

### backend/prediction1.py — Masters Santiago 2026
Predicts the title and top 3 for Masters Santiago 2026.
- Logistic regression on every VCT map since mid-2023, using 6 team-vs-team variables (Elo, full-buy win rate, first-kill share, pistol win rate, recent form, player rating)
- Simulates the playoff bracket 10,000 times and compares the odds against the real result

### backend/prediction2.py — NA Qualifier Playoffs
Picks every match in the VCT 2027 NA Qualifier Playoffs.
- Adds a per-player ML model, player Elo, Elo rank and head-to-head record
- Logs picks to `predictions/na_qualifier_playoffs.csv` and scores them as results come in

### upper_playoffs/ — Upper Quarterfinals, map by map
One script per quarterfinal (e.g. `NAQP_C9_QOR.py`).
- Win chance on every map in the pool, a predicted veto and a series pick
- Adds map win rate, round difference and map experience; only uses maps from before the match

### upper_playoffs/NAQP_YFP_SRB.py — Grand Final, YFP vs Shopify Rebellion Black
Same map-by-map setup (prints only, no results file), plus:
- Player history that follows players onto new rosters: career maps (all teams) and each player's own rating on each map
- Each player's most-played agents (rating, win rate), from their VLR match history
- Opponent-adjusted win rate, tier-1 share and opponent-adjusted player rating are shown as context; they were tested and didn't improve predictions, so the model doesn't use them

### backend/transfers_report.py — Do players get better after changing org?
Every org move since 2023 (10+ maps each side), last 30 maps before vs first 30 after, split by tier direction and by how good the player was before. Includes everyone who left Sentinels and both grand-final rosters.

### backend/team_stats.py — Team Variables
Prints each Masters Santiago playoff team's six variables going into the event.

## Setup

Needs Python 3.11+ (tested on 3.14).

```bash
pip install -r requirements.txt
```

To refresh GRID data with `src/fetch_grid.py`, create a `.env` file:

```bash
GRID_API_KEY=your_key_here
```

The prediction scripts work without a key, using the included `data/*.parquet` files.

## Usage

```bash
python backend/prediction1.py               # Masters Santiago prediction
python backend/prediction2.py               # NA Qualifier Playoffs picks
python upper_playoffs/NAQP_C9_QOR.py        # map-by-map quarterfinal pick
python backend/team_stats.py                # team variables
python upper_playoffs/NAQP_YFP_SRB.py        # Grand Final pick
python backend/transfers_report.py          # org-move study (offline)
```

- Each `upper_playoffs/` script is a full script for its own match, runs from any folder (or the VS Code Run button), and saves to `predictions/<script name>.csv` (except `NAQP_YFP_SRB.py`, which only prints).
- `prediction1.py` and `team_stats.py` run offline. Close the chart windows to let `prediction1.py` finish.
- `prediction2.py` and the `upper_playoffs/` scripts need internet: they read match pages from VLR.gg live.
- Running them rewrites `data/features_all.parquet`, `data/player_model.parquet` and the `predictions/*.csv` logs (created on first run, not committed).

Data from VLR.gg (via BrycePittler/VCT-Data) and GRID. Not affiliated with Riot Games, VLR.gg or GRID.
