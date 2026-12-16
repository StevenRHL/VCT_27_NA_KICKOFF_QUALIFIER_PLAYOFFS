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
- Uses the event-based rating and event-window stats (see below), with logistic regression
- Logs picks to `predictions/na_qualifier_playoffs.csv` and scores them as results come in

### vct2027_na_qualifier_playoffs/upper_playoffs/ — Upper Quarterfinals, map by map
One script per quarterfinal (e.g. `NAQP_C9_QOR.py`).
- Win chance on every map in the pool, a predicted veto and a series pick
- Adds map win rate, round difference and map experience; only uses maps from before the match

### vct2027_na_qualifier_playoffs/upper_playoffs/NAQP_YFP_SRB.py — Grand Final, YFP vs Shopify Rebellion Black
Same map-by-map setup (prints only, no results file), plus:
- Player history that follows players onto new rosters: career maps (all teams) and each player's own rating on each map
- Each player's most-played agents (rating, win rate), from their VLR match history
- Opponent-adjusted win rate, tier-1 share and opponent-adjusted player rating are shown as context; they were tested and didn't improve predictions, so the model doesn't use them

### red_bull_home_ground_2026/round_robin/ and brackets/ — Red Bull Home Ground 2026, match by match
One script per match (e.g. `round_robin/RBHG_ENVY_T1.py`, `brackets/RBHG_FNC_G2.py`), same layout as the qualifier scripts. Each plays the event's earlier series through the tier learner (blind, before match day), predicts the match and checks the pick against the real result. Prints only.

### red_bull_home_ground_2026/full_event/RBHG_FULL_EVENT.py — Home Ground, the whole event in one go
Uses only the ratings from before Day 1, frozen for the whole event: the favourite-always-wins bracket plus 100,000 simulations (chance to win the group, reach the semis and final, and win the title), then checks the champion against the real one. Prints only.

### red_bull_home_ground_2026/model_learn/ — Tier learner (partner vs open-qualifier teams)
Learns how far apart VCT partner teams and open-qualifier (OQ) teams are, starting from Red Bull Home Ground 2026, and saves it so every new event builds on it.
- Series-level Elo plus a learned tier gap `g`, like home advantage in football Elo: P(A wins) = 1 / (1 + 10^(-(R_A - R_B + g·s)/400)), where s = +1 partner vs OQ, -1 the reverse, 0 same tier
- Partners start from the repo's historical Elo, pulled 50% toward 1500 (rosters changed); OQ teams start at 1500 on their own scale
- Each series is predicted before its result is used, then ratings move by 32 × event weight × Bo weight (Bo1 0.6, Bo3 1.0, Bo5 1.2) × (result − prediction)
- After each event, `g` is re-fit on every partner-vs-OQ series so far (weighted log-likelihood + a prior of 100 ± 75)
- Saved in `learning/`: `state.json` (ratings, g, settings, every event learned), `series_log.csv` (every pre-match prediction) and `snapshots/`
- Tiers are in `red_bull_home_ground_2026/model_learn/team_tiers.json`; unknown teams count as OQ (with a warning)
- `model_learn/vct2027_na_qualifier_playoffs/upper_playoffs/` and `lower_playoffs/`: one script per bracket match (e.g. `NAQP_C9_QOR.py`), same layout as the qualifier scripts. Each plays every earlier series of the event through the learner blind (strictly before match day, in memory), predicts the match, and checks the pick against the real result. Prints only, saves nothing

### src/event_rating.py — Event-based team rating
Each event is its own unit, instead of resetting team Elo every January 1st and using 180/365-day windows.
- Ratings carry from event to event. At a team's first map of a new event, its rating keeps 90% of its distance from its tier's mean, and a bit less after a long break
- Each map moves the rating by K 12 × event weight × Bo weight: Masters/Champions 1.25, VCT leagues 1.0, Challengers 0.8, open qualifiers 0.6, off-season events 0.5
- The round score counts too, so a 13-2 moves the rating more than a 13-11. `PARAMS["mov"]` picks how (`"none"`, `"share"` or `"log"`, default `"log"`)
- `EventGlicko` is a second rating (Glicko-2) that also keeps track of how sure it is about each team (its RD). New teams start unsure and move fast, open-qualifier teams most of all. RD goes up with time off and at each new event, and goes down as the team plays
- Glicko scores each map by the share of rounds won, and updates once per day. `features.py` turns it into two variables: its win chance and the RD gap
- Also gives the rating going into the event, form inside the event and results over the last 3 events. `features.py` adds last-N-events versions of the map, pistol, first-kill and player-rating stats
- `python src/event_rating.py data/maps_all.parquet` re-tunes K, carry and the round-score mode on the 2025 H2 maps. Add `--glicko` to tune the Glicko-2 settings

Walk-forward backtest on all of 2026 (`python src/backtest.py data/features_all.parquet`), series log loss, lower is better:

| | all 2026 series (1,400) | VCT events only (579) |
|---|---|---|
| Old setup: year-reset Elo + day windows, logistic regression | 0.646 | 0.674 |
| Event rating + event windows, logistic regression | 0.646 | 0.670 |
| **Event rating + event windows + Glicko-2, logistic regression (live)** | **0.613** | **0.670** |
| Same, XGBoost | 0.653 | 0.671 |
| Glicko-2 alone | 0.627 | 0.670 |
| Event Elo alone (round margin) | 0.663 | 0.682 |
| Year-reset Elo alone | 0.671 | 0.709 |

Almost all of the Glicko-2 gain comes from outside VCT: Challengers, qualifiers and open qualifiers, where teams are newer and rosters change more. On VCT events it ties the old set.

XGBoost was tried for both the team model and the per-player model. With ~5,000 training maps it didn't beat logistic regression on the team model, even after tuning depth, regularisation and learning rate. On the player model it tied HistGradientBoosting (0.2702 vs 0.2697 rating points of error). `player_model.py` runs both and keeps the lower-error one.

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
python vct2027_na_qualifier_playoffs/upper_playoffs/NAQP_C9_QOR.py        # map-by-map quarterfinal pick
python backend/team_stats.py                # team variables
python vct2027_na_qualifier_playoffs/upper_playoffs/NAQP_YFP_SRB.py        # Grand Final pick
python backend/transfers_report.py          # org-move study (offline)
python src/backtest.py data/features_all.parquet   # event vs old features, logit vs GBM vs XGBoost

# Tier learner: save an event, learn it (0.5 for off-season events, 1.0 for official VCT)
python red_bull_home_ground_2026/model_learn/fetch_vlr_event.py 3121 "Red Bull Home Ground 2026"
python red_bull_home_ground_2026/model_learn/learner.py learn data/events/red_bull_home_ground_2026.csv --weight 0.5
python red_bull_home_ground_2026/model_learn/learner.py predict "FNATIC" "ENVY" --bo 5
python red_bull_home_ground_2026/model_learn/learner.py report
python red_bull_home_ground_2026/model_learn/learner.py learn <csv> --weight 1.0 --force   # re-learn: rebuilds from scratch, nothing counts twice
python red_bull_home_ground_2026/model_learn/learner.py reset
python red_bull_home_ground_2026/model_learn/vct2027_na_qualifier_playoffs/upper_playoffs/NAQP_C9_QOR.py   # learner pick for one bracket match
python red_bull_home_ground_2026/brackets/RBHG_FNC_G2.py                  # Home Ground Grand Final, learner pick
python red_bull_home_ground_2026/full_event/RBHG_FULL_EVENT.py            # Home Ground, whole event from pre-event ratings
python red_bull_home_ground_2026/model_learn/test_tier_learner.py                         # offline checks on a saved VLR page
```

- Each `vct2027_na_qualifier_playoffs/upper_playoffs/` script is a full script for its own match, runs from any folder (or the VS Code Run button), and saves to `predictions/<script name>.csv` (except `NAQP_YFP_SRB.py`, which only prints).
- `prediction1.py` and `team_stats.py` run offline. Close the chart windows to let `prediction1.py` finish.
- `prediction2.py` and the `vct2027_na_qualifier_playoffs/upper_playoffs/` scripts need internet: they read match pages from VLR.gg live.
- Running them rewrites `data/features_all.parquet`, `data/player_model.parquet` and the `predictions/*.csv` logs (created on first run, not committed).

Data from VLR.gg (via BrycePittler/VCT-Data) and GRID. Not affiliated with Riot Games, VLR.gg or GRID.
