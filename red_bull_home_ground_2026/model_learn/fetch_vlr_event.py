"""Save one VLR event's results, one row per series, for the tier learner.

Usage:
    python red_bull_home_ground_2026/model_learn/fetch_vlr_event.py 3121 "Red Bull Home Ground 2026"
        -> data/events/red_bull_home_ground_2026.csv
"""
import re
from datetime import datetime

import pandas as pd
import requests
from bs4 import BeautifulSoup

# Work from the project folder, wherever this is launched from
import os, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
os.chdir(ROOT)

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"}
COLUMNS = ["event", "date", "stage", "team1", "team2", "score1", "score2", "best_of", "match_url"]


def text(el):
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip() if el else ""


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def parse_event(html, event_name):
    """Every played series on an event's match list, in page order."""
    soup = BeautifulSoup(html, "html.parser")
    rows, date = [], None
    for el in soup.select(".wf-label.mod-large, a.wf-module-item.match-item"):
        # A date header: only its own text ("Sat, December 12, 2026"), not the "Today" tag inside
        if "wf-label" in el.get("class", []):
            own = " ".join(s.strip() for s in el.find_all(string=True, recursive=False) if s.strip())
            date = datetime.strptime(own, "%a, %B %d, %Y").strftime("%Y-%m-%d")
            continue
        teams = el.select(".match-item-vs-team")
        if len(teams) != 2:
            continue
        names = [text(t.select_one(".match-item-vs-team-name")) for t in teams]
        scores = [text(t.select_one(".match-item-vs-team-score")) for t in teams]
        if not all(s.isdigit() for s in scores):   # not played yet
            continue
        s1, s2 = int(scores[0]), int(scores[1])
        if max(s1, s2) >= 13:      # Bo1: VLR shows the round score, store it as 1-0
            best_of = 1
            s1, s2 = int(s1 > s2), int(s2 > s1)
        else:
            best_of = 5 if max(s1, s2) == 3 else 3
        rows.append({"event": event_name, "date": date, "stage": text(el.select_one(".match-item-event-series")),
                     "team1": names[0], "team2": names[1], "score1": s1, "score2": s2,
                     "best_of": best_of, "match_url": "https://www.vlr.gg" + el["href"]})
    return pd.DataFrame(rows, columns=COLUMNS)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    event_id, event_name = sys.argv[1], sys.argv[2]

    # One request for the whole match list
    r = requests.get(f"https://www.vlr.gg/event/matches/{event_id}/?series_id=all", headers=HEADERS, timeout=45)
    r.raise_for_status()
    series = parse_event(r.text, event_name)

    out = pathlib.Path("data/events") / f"{slug(event_name)}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    series.to_csv(out, index=False)
    print(f"💾 {len(series)} played series -> {out}")
    print(series.groupby(["stage", "best_of"], sort=False).size().to_string())
