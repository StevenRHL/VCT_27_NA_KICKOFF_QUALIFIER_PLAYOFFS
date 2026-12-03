"""Walk-forward backtest: train on the past, score on later events it never saw.

Usage:
    python src/backtest.py data/features.parquet
"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "elo_k32_diff", "map_wr_diff", "map_round_diff_diff", "form_diff", "pistol_wr_diff",
    "fullbuy_wr_diff", "fk_share_diff", "player_rating_diff", "roster_continuity_diff",
]
VALID_START, TEST_START = "2025-07-01", "2026-01-01"


def mirror(df):
    """Add each map flipped (B vs A) so the model can't learn anything from name order."""
    flip = df.copy()
    for c in FEATURES:
        flip[c] = -flip[c]
    flip["a_won"] = 1 - flip["a_won"]
    return pd.concat([df, flip], ignore_index=True)


def symmetric_proba(model, df):
    p = model.predict_proba(df[FEATURES])[:, 1]
    flipped = df[FEATURES].copy() * -1
    q = model.predict_proba(flipped)[:, 1]
    return (p + (1 - q)) / 2


def series_prob(map_probs, wins_needed):
    """P(A wins series) from per-map probabilities in play order (first to `wins_needed`)."""
    states = {(0, 0): 1.0}
    total = 0.0
    for p in map_probs:
        nxt = {}
        for (a, b), w in states.items():
            for (da, db), pr in (((1, 0), p), ((0, 1), 1 - p)):
                na, nb = a + da, b + db
                if na == wins_needed:
                    total += w * pr
                elif nb < wins_needed:
                    nxt[(na, nb)] = nxt.get((na, nb), 0) + w * pr
        states = nxt
    return total


def series_table(df, p_col, neutral_col):
    rows = []
    for mid, g in df.sort_values("first_row_id").groupby("match_id"):
        a_maps, b_maps = g["a_series_maps"].iloc[0], g["b_series_maps"].iloc[0]
        if "best_of" in g.columns and g["best_of"].notna().all():
            need = int(g["best_of"].iloc[0]) // 2 + 1   # Bo1 -> 1, Bo3 -> 2, Bo5 -> 3
            if max(a_maps, b_maps) != need:
                continue  # incomplete series
        else:
            need = max(a_maps, b_maps)
            if need not in (2, 3):
                continue  # incomplete series in the export (old data has no best_of)
        probs = list(g[p_col])
        # Maps never played (e.g. the decider in a 2-0) were picked in the veto but aren't
        # in the data: use the map-agnostic probability for them.
        probs += [g[neutral_col].mean()] * (2 * need - 1 - len(probs))
        rows.append({"match_id": mid, "team_a": g["team_a"].iloc[0], "team_b": g["team_b"].iloc[0],
                     "tournament": g["tournament"].iloc[0], "p_a": series_prob(probs, need),
                     "a_won": int(a_maps > b_maps), "a_maps": a_maps, "b_maps": b_maps})
    return pd.DataFrame(rows)


def score(name, y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {"model": name, "n": len(y), "accuracy": accuracy_score(y, p > 0.5),
            "log_loss": log_loss(y, p, labels=[0, 1]), "brier": brier_score_loss(y, p)}


def main(path):
    f = pd.read_parquet(path)
    f["fullbuy_wr_diff"] = f["fullbuy_wr_diff"].fillna(0)
    # Skip each team's first maps in the data: no history yet, features are all priors.
    f = f[f["date"] >= "2023-06-01"].copy()

    train = f[f["date"] < VALID_START]
    valid = f[(f["date"] >= VALID_START) & (f["date"] < TEST_START)]
    test = f[f["date"] >= TEST_START]
    print(f"train {len(train)} maps | valid {len(valid)} | test {len(test)} (2026 Kickoff + Masters Santiago)\n")

    # Elo baseline: pick K on validation
    for k in (16, 24, 32, 48):
        p = 1 / (1 + 10 ** (-valid[f"elo_k{k}_diff"] / 400))
        print(f"  Elo K={k}: valid log loss {log_loss(valid['a_won'], p):.4f}")

    results = []
    for split_name, fit_df, eval_df in (("valid", train, valid), ("test", pd.concat([train, valid]), test)):
        logit = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, fit_intercept=False))
        logit.fit(mirror(fit_df)[FEATURES], mirror(fit_df)["a_won"])
        gbm = GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=2,
                                         subsample=0.8, random_state=37)
        gbm.fit(mirror(fit_df)[FEATURES], mirror(fit_df)["a_won"])

        e = eval_df.copy()
        e["p_elo"] = 1 / (1 + 10 ** (-e["elo_k32_diff"] / 400))
        e["p_logit"] = symmetric_proba(logit, e)
        e["p_gbm"] = symmetric_proba(gbm, e)
        neutral = e.copy()
        for c in ("map_wr_diff", "map_round_diff_diff"):
            neutral[c] = 0.0
        e["p_logit_neutral"] = symmetric_proba(logit, neutral)
        e["p_gbm_neutral"] = symmetric_proba(gbm, neutral)
        e["p_elo_neutral"] = e["p_elo"]

        for m in ("elo", "logit", "gbm"):
            r = score(m, e["a_won"], e[f"p_{m}"]); r.update(split=split_name, level="map"); results.append(r)
            s = series_table(e, f"p_{m}", f"p_{m}_neutral")
            r = score(m, s["a_won"], s["p_a"]); r.update(split=split_name, level="series"); results.append(r)

        if split_name == "test":
            coefs = pd.Series(logit[-1].coef_[0], index=FEATURES).sort_values()
            print("\nLogistic coefficients (standardised):\n" + coefs.round(3).to_string())

    out = pd.DataFrame(results)[["split", "level", "model", "n", "accuracy", "log_loss", "brier"]]
    print("\n" + out.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
