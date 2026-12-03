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

| Match | Pick | Result |
| --- | --- | --- |
| Cloud9 vs QoR | Cloud9 62% | ✅ Cloud9 2-0 |
| YFP vs Oafs | Oafs 74% | ❌ YFP 2-0 |
| ENVY vs Wildcard | Wildcard 74% | ❌ ENVY 2-1 |
| Shopify Rebellion Black vs counterfeit | counterfeit 62% | ✅ counterfeit 2-0 |

### backend/team_stats.py — Team Variables
Prints each Masters Santiago playoff team's six variables going into the event.

## Setup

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
```

Data from VLR.gg (via BrycePittler/VCT-Data) and GRID. Not affiliated with Riot Games, VLR.gg or GRID.
