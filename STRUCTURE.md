# Project structure (keep this layout)

This is the layout I want going forward. New work should follow it rather than reorganise it.

```
valorant_predictions/
├── backend/            event-level prediction scripts
│   ├── prediction1.py      Masters Santiago 2026: 6-variable model + 10,000-run bracket simulation
│   ├── prediction2.py      NA Qualifier Playoffs: picks every upcoming match, logs and scores them
│   ├── team_stats.py       prints each playoff team's variables
│   └── transfers_report.py do players get better after changing org? (offline)
├── upper_playoffs/     one script per match, map by map
│   └── NAQP_<TEAM1>_<TEAM2>.py   e.g. NAQP_C9_QOR.py, NAQP_YFP_SRB.py (Grand Final, prints only)
├── src/                shared helpers, imported by the scripts above
│   ├── build_dataset.py    VLR export CSV -> data/maps.parquet
│   ├── fetch_grid.py       GRID API -> data/maps_grid.parquet
│   ├── scrape_vlr.py       VLR.gg scraping (requests + BeautifulSoup)
│   ├── merge_maps.py       combines the three sources -> data/maps_all.parquet
│   ├── players.py          one spelling per player ("Zander" / "zander")
│   ├── features.py         as-of team features (Elo, form, map stats, player Elo, ...)
│   ├── player_model.py     per-player gradient-boosting model
│   ├── backtest.py         walk-forward backtest + series_prob()
│   ├── agents.py           each player's agents and maps from their VLR match history
│   ├── transfers.py        player stints and before/after ratings when they change org
│   └── data_report.py      Excel dump of the data for checking by hand
├── data/               parquet files (caches and scratch files are gitignored)
├── predictions/        CSV outputs, created on first run (gitignored)
│   ├── na_qualifier_playoffs.csv   prediction2.py's running log
│   └── NAQP_<TEAM1>_<TEAM2>.csv    one per upper_playoffs script
├── README.md
├── STRUCTURE.md        this file
└── requirements.txt
```

## Rules for each `upper_playoffs/` script

- **One match per file.** Name it `NAQP_<TEAM1>_<TEAM2>.py`. It writes only to `predictions/NAQP_<TEAM1>_<TEAM2>.csv`, which it overwrites on each run.
- **Self-contained.** It reads top to bottom as a full script. Copy it for a new match and change only the match block (`TEAM_1`, `TEAM_2`, `MATCH_ID`, `HREF`, `ROUND`, `EVENT_ID`, `LOG`).
- **Runs from anywhere.** It starts with the same three lines, which make it work from any folder or the VS Code Run button:
  ```python
  import os, sys, pathlib
  ROOT = pathlib.Path(__file__).resolve().parent.parent
  os.chdir(ROOT)
  sys.path.insert(0, str(ROOT / "src"))
  ```
- **Scratch files** go to `data/_naqp_<MATCH_ID>_*.parquet`, which is gitignored.
- **Blind.** It only uses maps from before match day, then scores itself against the real result once the match has been played.

## Rules for the project

- Shared logic lives in `src/`. Scripts import from it instead of copying it.
- Data comes from three sources: the VLR.gg export (to Mar 2026), GRID (Mar to Oct 2026) and VLR.gg scraping (Nov 2026 on).
- Secrets go in `.env`, which is never committed.
