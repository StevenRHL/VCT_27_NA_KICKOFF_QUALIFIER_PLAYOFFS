"""Checks for the tier learner. Runs offline on a saved VLR page.

    python red_bull_home_ground_2026/model_learn/test_tier_learner.py      (or: pytest red_bull_home_ground_2026/model_learn)
"""
import json
import pathlib
import sys
import tempfile

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch_vlr_event
import learner

FIXTURE = HERE / "fixtures" / "vlr_event_3121.html"   # vlr.gg/event/matches/3121/?series_id=all, saved 2026-12-15
EVENT = "Red Bull Home Ground 2026"


def home_ground():
    return fetch_vlr_event.parse_event(FIXTURE.read_text(), EVENT)


def test_parser_on_fixture():
    s = home_ground()
    assert list(s.columns) == fetch_vlr_event.COLUMNS
    assert len(s) == 25
    counts = s.groupby("stage", sort=False)["best_of"].agg(["size", "first"])
    assert counts.loc["Day 1"].tolist() == [10, 3] and counts.loc["Day 2"].tolist() == [10, 3]
    assert counts.loc["Quarterfinals"].tolist() == [2, 1]
    assert counts.loc["Semifinals"].tolist() == [2, 3]
    gf = s[s["stage"] == "Grand Final"].iloc[0]
    assert (gf.team1, gf.team2, gf.score1, gf.score2, gf.best_of) == ("FNATIC", "G2 Esports", 3, 0, 5)
    # Bo1 round scores are stored as 1-0
    assert set(map(tuple, s[s["best_of"] == 1][["score1", "score2"]].values)) == {(1, 0)}
    assert s["date"].iloc[0] == "2026-12-11" and s["date"].iloc[-1] == "2026-12-14"


def test_partner_vs_oq_upsets():
    s = home_ground()
    tiers = learner.load_tiers()
    cross = s[s.team1.map(tiers) != s.team2.map(tiers)]
    assert len(cross) == 11
    oq_wins = set()
    for r in cross.itertuples():
        winner, loser = (r.team1, r.team2) if int(r.score1) > int(r.score2) else (r.team2, r.team1)
        if tiers[winner] == "open_qualifier":
            oq_wins.add((winner, loser))
    assert oq_wins == {("Shopify Rebellion Black", "ZETA DIVISION"), ("YFP", "FNATIC"), ("ENVY", "T1")}


def test_series_conversion():
    for p3 in (0.2, 0.5, 0.73):
        q = learner.bo3_to_map(p3)
        assert abs(q * q * (3 - 2 * q) - p3) < 1e-9
    assert abs(learner.series_chance(0.5, 5) - 0.5) < 1e-9
    assert learner.series_chance(0.7, 5) > 0.7 > learner.series_chance(0.7, 1)


def _final(tmp):
    state = json.loads((tmp / "state.json").read_text())
    log = pd.read_csv(tmp / "series_log.csv")
    return state["ratings"], state["g"], len(log), [(e["event"], e["weight"]) for e in state["events"]]


def test_force_matches_clean_run():
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        hg = d / "home_ground.csv"
        home_ground().to_csv(hg, index=False)
        fake = d / "fake.csv"
        pd.DataFrame([
            ["Fake Cup", "2027-01-10", "Final", "ENVY", "Sentinels", 2, 1, 3, ""],
            ["Fake Cup", "2027-01-10", "Final", "G2 Esports", "YFP", 0, 1, 1, ""],
            ["Fake Cup", "2027-01-11", "Final", "FNATIC", "ENVY", 3, 2, 5, ""],
        ], columns=fetch_vlr_event.COLUMNS).to_csv(fake, index=False)

        # Clean run: Home Ground at 0.5, then Fake Cup at 1.0
        learner.LEARN = d / "clean"
        learner.cmd_learn(hg, 0.5, False)
        learner.cmd_learn(fake, 1.0, False)
        clean = _final(learner.LEARN)

        # Learning the same event twice is blocked
        try:
            learner.cmd_learn(fake, 1.0, False)
            raise AssertionError("second learn was not blocked")
        except SystemExit:
            pass

        # Forced run: Fake Cup first learned with the wrong weight, then forced to 1.0
        learner.LEARN = d / "forced"
        learner.cmd_learn(hg, 0.5, False)
        learner.cmd_learn(fake, 0.3, False)
        learner.cmd_learn(fake, 1.0, True)
        assert _final(learner.LEARN) == clean

        # Forcing the first event replays the later one after it, still identical
        learner.cmd_learn(hg, 0.5, True)
        assert _final(learner.LEARN) == clean
        assert clean[2] == 28


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"✔ {name}")
