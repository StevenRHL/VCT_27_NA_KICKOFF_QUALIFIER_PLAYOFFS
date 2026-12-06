"""One name per player: VLR, GRID and the export spell some players differently ("zander" / "Zander").

Two spellings that differ only in upper/lower case are the same player when they played for the same org
(e.g. "QoR" and "QoR Gaming"), or when they're in CONFIRMED_SAME (checked by hand on their VLR player page).
Otherwise they stay apart: "Cloud" (Fnatic) and "cloud" (Oblivion) are different people.

Usage:
    import players
    maps = players.canonical(maps)   # rewrites `players` and `player_ratings` to one spelling each
"""
import json
import re
from collections import defaultdict

import pandas as pd

# Checked on VLR (player page team history), lower case
CONFIRMED_SAME = {
    "kyu",     # vlr.gg/player/30470: M80 -> Sentinels -> M80 -> Shopify Rebellion Black
    "toozy",   # vlr.gg/player/20959: Nightblood Gaming -> YFP
}


def org(team):
    """Strip suffixes so 'QoR Gaming', 'QoR' and 'Karmine Corp (1)' compare as one org."""
    t = re.sub(r"\(\d+\)", "", str(team).lower())
    t = re.sub(r"\b(gaming|esports|esport|e-sports|team)\b", "", t)
    return re.sub(r"[^a-z0-9]", "", t)


def alias_table(maps):
    """{spelling: canonical spelling}, canonical = the most recent spelling of that player."""
    seen = defaultdict(lambda: {"orgs": set(), "last": pd.Timestamp.min})
    for team, names, date in zip(maps["team"], maps["players"], maps["date"]):
        for p in str(names).split("|"):
            s = seen[p]
            s["orgs"].add(org(team))
            s["last"] = max(s["last"], date)

    by_lower = defaultdict(list)
    for p in seen:
        by_lower[p.lower()].append(p)

    alias = {}
    for low, variants in by_lower.items():
        if len(variants) == 1:
            continue
        # union spellings that share an org (or all of them, if confirmed by hand)
        groups = [[v] for v in variants]
        merged = True
        while merged:
            merged = False
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    oi = set().union(*(seen[v]["orgs"] for v in groups[i]))
                    oj = set().union(*(seen[v]["orgs"] for v in groups[j]))
                    if low in CONFIRMED_SAME or oi & oj:
                        groups[i] += groups.pop(j)
                        merged = True
                        break
                if merged:
                    break
        for g in groups:
            keep = max(g, key=lambda v: seen[v]["last"])
            for v in g:
                if v != keep:
                    alias[v] = keep
    return alias


def canonical(maps, alias=None):
    """Return a copy of `maps` with every player under one spelling."""
    alias = alias_table(maps) if alias is None else alias
    if not alias:
        return maps
    out = maps.copy()
    out["players"] = [
        "|".join(sorted(alias.get(p, p) for p in str(s).split("|"))) for s in out["players"]
    ]

    def fix(raw):
        if not isinstance(raw, str):
            return raw
        try:
            d = json.loads(raw)
        except ValueError:
            return raw
        return json.dumps({alias.get(k, k): v for k, v in d.items()})

    out["player_ratings"] = out["player_ratings"].map(fix)
    return out
