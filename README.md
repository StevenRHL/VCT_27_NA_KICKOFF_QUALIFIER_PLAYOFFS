# Valorant Match Winner Predictions

Predicting VCT results with machine learning, in the style of
[mar-antaya/2025_f1_predictions](https://github.com/mar-antaya/2025_f1_predictions).
Scripts are numbered by event: `prediction1.py` is Masters Santiago 2026.

## backend/

The three scripts you run live in `backend/`. Each one switches to the project folder first, so
`data/`, `src/` and `predictions/` are found wherever you launch it from.

| File | What it does |
| --- | --- |
| `backend/prediction1.py` | Masters Santiago 2026. Trains the 6-variable model on every VCT map before the event, simulates the playoff bracket 10,000 times, prints title and top-3 chances against the actual result, and plots full-buy win rate vs title chance and feature importance |
| `backend/prediction2.py` | VCT 2027 NA Qualifier Playoffs. Adds the player and head-to-head variables, picks every upcoming match, scores the finished ones and logs to `predictions/na_qualifier_playoffs.csv` |
| `backend/team_stats.py` | Prints each Masters Santiago playoff team's six variables going into the event. These are the numbers hard-coded in `prediction1.py` (team Elo, full-buy win rate, and so on) |

`src/` holds the helpers they use (data building, features, player model, scrapers, backtest).

## Variables

Each one is "team A minus team B" for a map, using only matches played before it.

| Variable | What it is | Why it matters |
| --- | --- | --- |
| TeamElo | Map-level Elo, 75% carried over each new season | Overall team strength |
| FullBuyWinRate | Round win rate when both teams full-buy (180 days) | Pure gunfights, no eco luck |
| FirstKillShare | Share of opening duels won | Win it: 5v4. Lose it: 4v5 |
| PistolWinRate | Win rate in rounds 1 and 13 (180 days) | Swings the next 2-3 rounds |
| RecentForm | Map win rate weighted to the last 30 days | How they're playing right now |
| PlayerRating | Starting five's average VLR rating (180 days, any team) | Individual skill |

`backend/team_stats.py` prints these for each playoff team.

## Model

- Logistic regression on every VCT map from mid-2023, each map added both ways round.
- Map win chance becomes a series win chance (best of 3 or 5).
- The playoff bracket is simulated 10,000 times for title and top-3 chances.
- Gradient boosting was tested too and scored lower here.

## Results

Tested by date: trained before 2026, scored on 2026 matches it never saw.

| | Maps | Series |
| --- | --- | --- |
| This model | 57.5% | 63.2% (144 series) |
| Elo only | 54.6% | 58.3% |

Masters Santiago 2026 prediction: 🥇 G2 Esports, 🥈 NRG, 🥉 Paper Rex.
Actual: 🥇 Nongshim RedForce, 🥈 Paper Rex, 🥉 NRG (the model gave Nongshim 8%).

## Run it

```bash
pip install -r requirements.txt
python backend/team_stats.py     # team variables going into Masters Santiago
python backend/prediction1.py    # uses data/features.parquet (included)
```

To rebuild the data from scratch, unzip `VCTdata.zip` from
https://github.com/BrycePittler/VCT-Data into `data/`, then:

```bash
python src/build_dataset.py data/VCTdata.csv data/maps.parquet
python src/features.py data/maps.parquet data/features.parquet
python src/backtest.py data/features.parquet     # compares models
```

## backend/prediction2.py: VCT 2027 NA Qualifier Playoffs (match-by-match picks)

Adds three models on top of the team ones:

| Variable | What it is |
| --- | --- |
| PlayerModel | ML model per player (gradient boosting, refit every quarter) predicting next-map rating from recent/career rating and the strength of opponents faced; team = mean of the five |
| PlayerElo | Each player's own Elo, so a new roster of known players isn't "unknown" |
| EloRank | Where the team's Elo sits among active teams (0 = bottom, 1 = top) |
| HeadToHead | Map win rate against this exact opponent over the last year, shrunk to 50% |

Data: VLR export (to Mar 2026) + GRID API (VCT 2026 and Americas Challengers 2025–26; VLR rating
stand-in fitted on Masters Santiago, R² 0.93) + VLR scrape of the NA open qualifier and playoffs.

Tested on 1,434 tier-2/3 maps since June 2026: 66.5% vs 63.5% for Elo only (log loss 0.630 vs 0.667).
Between top-ranked teams (56 maps) it's level with Elo, so treat close picks as close.

```bash
python src/fetch_grid.py data/maps_grid.parquet               # needs GRID_API_KEY in .env
python src/scrape_vlr.py data/maps_vlr.parquet 3179:2 3186:3  # playoffs, open qualifier
python src/merge_maps.py data/maps_all.parquet
python backend/prediction2.py   # picks + logs them to predictions/; re-run each matchday to score
```

## Data

VLR.gg data via the BrycePittler/VCT-Data export: LOCK//IN 2023 to Masters Santiago 2026 (3,591 maps).
Not affiliated with Riot Games, VLR.gg or GRID. Non-commercial project.

## upper_playoffs/: map-by-map picks for the Upper Quarterfinals

One standalone script per quarterfinal; only the match block at the top differs. Run from the project
folder, e.g. `python upper_playoffs/NAQP_C9_QOR.py`. Each reads the
match page off VLR (date, Bo, veto, result), re-scrapes the event, and gives a win chance on every map in the
pool (Abyss, Bind, Corrode, Haven, Lotus, Summit, Sunset), a predicted veto (ban your worst, pick your best),
the series pick, then scores it against the real maps. Blind: only maps from before the match day are used.

On top of backend/prediction2.py's variables it adds MapWinRate, MapRoundDiff and MapExperience (last year on that
map, shrunk to the team's overall rate). On 1,434 tier-2/3 maps since June 2026: log loss 0.630 -> 0.624,
accuracy about the same. Picks go to `predictions/naqp_map_picks.csv`.

| Match | Pick | Result |
| --- | --- | --- |
| Cloud9 vs QoR | Cloud9 62% | ✅ Cloud9 2-0 |
| YFP vs Oafs | Oafs 74% | ❌ YFP 2-0 |
| ENVY vs Wildcard | Wildcard 74% | ❌ ENVY 2-1 |
| Shopify Rebellion Black vs counterfeit | counterfeit 62% | ✅ counterfeit 2-0 |

Series 2/4, maps 5/9.
