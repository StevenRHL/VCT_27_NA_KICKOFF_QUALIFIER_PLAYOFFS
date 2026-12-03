"""Write everything the model trains on to one Excel file so it can be checked by hand.

Usage:
    python src/data_report.py data/maps_all.parquet data_check.xlsx

Sheets:
    Read me         what each tier and source means
    Events          every tournament: source, tier, maps, matches, teams, dates
    Playoff teams   the 16 NA Qualifier Playoffs teams: how they got in, what history the model has on them
    Open qualifier  every NA open qualifier match, with a vlr.gg link
    Challengers     every Challengers 2026 map (GRID)
    All maps        one row per map from every source
"""
import sys

import pandas as pd

TIER_MEANING = {1: "VCT (partnered leagues, Masters, Champions)",
                2: "Challengers 2026 leagues + VCT 2027 NA Qualifier Playoffs",
                3: "VCT 2027 NA Open Qualifier (anyone can enter)"}
SOURCE_MEANING = {"export": "VLR.gg export (BrycePittler/VCT-Data), Jun 2023 to Masters Santiago 2026",
                  "grid": "GRID API (official data), Mar to Oct 2026. Ratings are a stand-in from kills/deaths/damage",
                  "vlr": "Scraped from vlr.gg: NA Open Qualifier (event 3186) + NA Qualifier Playoffs (event 3179)"}


def one_row_per_map(maps):
    a = maps.sort_values("team").groupby(["match_id", "map"]).nth(0)
    b = maps.sort_values("team").groupby(["match_id", "map"]).nth(1)
    a, b = a.set_index(["match_id", "map"]), b.set_index(["match_id", "map"])
    out = pd.DataFrame({
        "date": a["date"].dt.date, "source": a["source"], "tier": a["tier"], "tournament": a["tournament"],
        "stage": a["stage"], "team_a": a["team"], "team_b": b["team"],
        "rounds_a": a["rounds_won"], "rounds_b": a["rounds_lost"],
        "map_winner": a["team"].where(a["won"] == 1, b["team"]),
        "series_a": a["maps_won_in_series"], "series_b": b["maps_won_in_series"],
        "players_a": a["players"].str.replace("|", ", "), "players_b": b["players"].str.replace("|", ", "),
    }).reset_index()
    out["link"] = [f"https://www.vlr.gg/{i}" if s != "grid" else "" for i, s in zip(out["match_id"], out["source"])]
    return out.sort_values(["date", "match_id", "map"]).reset_index(drop=True)


def series(per_map):
    s = per_map.groupby("match_id").agg(
        date=("date", "first"), tournament=("tournament", "first"), stage=("stage", "first"),
        team_a=("team_a", "first"), team_b=("team_b", "first"),
        maps_a=("series_a", "first"), maps_b=("series_b", "first"),
        maps=("map", lambda m: ", ".join(m)), link=("link", "first")).reset_index()
    s["winner"] = s["team_a"].where(s["maps_a"] > s["maps_b"], s["team_b"])
    return s.sort_values(["date", "stage", "match_id"])


def playoff_teams(maps, oq_series):
    po = maps[maps["tournament"].str.contains("Qualifier Playoffs")]
    rows = []
    for team in sorted(po["team"].unique()):
        before = maps[(maps["team"] == team) & (maps["date"] < po["date"].min())]
        oq = oq_series[(oq_series["team_a"] == team) | (oq_series["team_b"] == team)]
        if len(oq):
            wins = (oq["winner"] == team).sum()
            last = oq.iloc[-1]
            route = (f"Open qualifier: {last['stage'].split(':')[0]}, won {wins} of {len(oq)} matches, "
                     f"last match {last['stage'].split(': ')[-1]} ({'won' if last['winner'] == team else 'lost'})")
        else:
            route = "Not in the open qualifier data (invited / seeded straight into the playoffs)"
        hist = before.groupby("tournament").agg(n=("map", "size"), d=("date", "max")).sort_values("d")
        rows.append({
            "team": team, "how they got here": route,
            "maps of history before playoffs": len(before),
            "of which open qualifier": int(before["tier"].eq(3).sum()),
            "of which Challengers 2026": int(before["tournament"].str.startswith("Challengers").sum()),
            "of which VCT": int(before["tier"].eq(1).sum()),
            "last roster used": po[po["team"] == team].sort_values("date")["players"].iloc[-1].replace("|", ", "),
            "events (maps)": "; ".join(f"{t} ({n})" for t, n in hist["n"].items()),
        })
    return pd.DataFrame(rows)


def main(src, dst):
    maps = pd.read_parquet(src)
    maps["match_id"] = maps["match_id"].astype(str)
    per_map = one_row_per_map(maps)

    events = per_map.groupby(["source", "tier", "tournament"]).agg(
        maps=("map", "size"), matches=("match_id", "nunique"), first=("date", "min"), last=("date", "max")).reset_index()
    events["teams"] = [maps.loc[maps["tournament"] == t, "team"].nunique() for t in events["tournament"]]
    events["tier meaning"] = events["tier"].map(TIER_MEANING)
    events = events.sort_values(["first"])

    oq = series(per_map[per_map["tournament"].str.contains("Open Qualifier")])
    readme = pd.DataFrame(
        [("Tier " + str(k), v) for k, v in TIER_MEANING.items()]
        + [("Source: " + k, v) for k, v in SOURCE_MEANING.items()]
        + [("Note", "Teams were renamed to one name across sources. A qualifier team with 3+ of the same players as "
                    "a team from the 120 days before takes over that team's history (e.g. NRG Academy -> Maryville University)."),
           ("Note", "GRID rows have no vlr.gg link. Rounds and maps can be checked on vlr.gg by event and date."),
           ("Note", "Each map is one row here; the model sees it twice (team A vs B and B vs A).")],
        columns=["what", "meaning"])

    with pd.ExcelWriter(dst) as xl:
        readme.to_excel(xl, sheet_name="Read me", index=False)
        events.to_excel(xl, sheet_name="Events", index=False)
        playoff_teams(maps, oq).to_excel(xl, sheet_name="Playoff teams", index=False)
        oq.to_excel(xl, sheet_name="Open qualifier", index=False)
        per_map[per_map["tournament"].str.startswith("Challengers")].to_excel(xl, sheet_name="Challengers", index=False)
        per_map.to_excel(xl, sheet_name="All maps", index=False)
        for ws in xl.book.worksheets:
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 8), 70)
    print(f"wrote {dst}: {len(events)} events, {len(per_map)} maps, {len(oq)} open-qualifier matches")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
