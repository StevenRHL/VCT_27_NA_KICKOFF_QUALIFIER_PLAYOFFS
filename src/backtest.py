"""Walk-forward backtest: train on the past, score on later events it never saw.

Compares the time-window features (year-reset Elo, 180/365-day stats) with the event-based ones
(event Elo, last-N-events stats), each through logistic regression, sklearn GBM and XGBoost.

Usage:
    python src/backtest.py data/features_all.parquet
    python src/backtest.py data/features_all.parquet --tune-event   # first re-tune the event Elo (carry, K)
"""
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# the live set in backend/prediction2.py (year-reset Elo, day windows)
FEATURES_TIME = [
    "elo_k32_diff", "elo_rank_diff", "player_model_diff", "player_elo_diff", "player_rating_diff",
    "h2h_wr_diff", "form_diff", "pistol_wr_diff", "fk_share_diff", "tier_diff",
]
# event-based: event Elo and last-N-events windows in place of the year/day ones
FEATURES_EVENT = [
    "event_elo_diff", "event_start_elo_diff", "elo_rank_diff", "player_model_diff", "player_elo_diff",
    "player_rating_ev_diff", "h2h_wr_diff", "in_event_form_diff", "last_events_wr_diff",
    "last_events_adj_diff", "pistol_wr_ev_diff", "fk_share_ev_diff", "map_wr_ev_diff", "tier_diff",
]
# event set plus the Glicko-2 rating (src/event_rating.py EventGlicko): its win logit and RD gap
FEATURES_EVENT2 = FEATURES_EVENT + ["glicko_logit_diff", "glicko_phi_diff"]
FEATURE_SETS = {"time": FEATURES_TIME, "event": FEATURES_EVENT, "event2": FEATURES_EVENT2}
DECREASING = {"tier_diff"}          # tier 1 is VCT, 3 open qualifier: a higher number is weaker
FREE = {"events_played_diff", "glicko_phi_diff"}   # no direction forced
VALID_START, TEST_START = "2025-07-01", "2026-01-01"
XGB_PARAMS = dict(max_depth=2, learning_rate=0.03, n_estimators=1500, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=20, reg_lambda=5.0, random_state=37)


def mirror(df, features):
    """Add each map flipped (B vs A) so the model can't learn anything from name order."""
    flip = df.copy()
    for c in features:
        flip[c] = -flip[c]
    flip["a_won"] = 1 - flip["a_won"]
    return pd.concat([df, flip], ignore_index=True)


def symmetric_proba(model, df, features):
    p = model.predict_proba(df[features])[:, 1]
    q = model.predict_proba(df[features] * -1)[:, 1]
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
                     "tournament": g["tournament"].iloc[0], "event_tier": g["event_tier"].iloc[0],
                     "p_a": series_prob(probs, need), "a_won": int(a_maps > b_maps),
                     "a_maps": a_maps, "b_maps": b_maps})
    return pd.DataFrame(rows)


def score(name, y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {"model": name, "n": len(y), "accuracy": accuracy_score(y, p > 0.5),
            "log_loss": log_loss(y, p, labels=[0, 1]), "brier": brier_score_loss(y, p)}


def make_logit():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, fit_intercept=False))


def make_gbm():
    return GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=2,
                                      subsample=0.8, random_state=37)


def make_xgb(features, n_estimators=None, early_stopping=None):
    mono = tuple(-1 if c in DECREASING else 0 if c in FREE else 1 for c in features)
    params = {**XGB_PARAMS, "monotone_constraints": mono, "eval_metric": "logloss"}
    if n_estimators:
        params["n_estimators"] = n_estimators
    if early_stopping:
        params["early_stopping_rounds"] = early_stopping
    return XGBClassifier(**params)


def fit_xgb(fit_df, features, eval_df=None, n_estimators=None):
    """XGBoost on mirrored maps; with eval_df it stops early on it and returns the best round count."""
    m = mirror(fit_df, features)
    if eval_df is not None:
        model = make_xgb(features, early_stopping=100)
        e = mirror(eval_df, features)
        model.fit(m[features], m["a_won"], eval_set=[(e[features], e["a_won"])], verbose=False)
        return model, model.best_iteration + 1
    model = make_xgb(features, n_estimators=n_estimators)
    model.fit(m[features], m["a_won"])
    return model, n_estimators


def load(path):
    f = pd.read_parquet(path)
    f["match_id"] = f["match_id"].astype(str)
    pm_path = pathlib.Path(path).with_name("player_model.parquet")
    if pm_path.exists():
        pm = pd.read_parquet(pm_path)[["match_id", "map", "team", "player_model"]]
        pm["match_id"] = pm["match_id"].astype(str)
        for side in ("a", "b"):
            f = f.merge(pm.rename(columns={"team": f"team_{side}", "player_model": f"player_model_{side}"}),
                        on=["match_id", "map", f"team_{side}"], how="left")
        f["player_model_diff"] = (f["player_model_a"] - f["player_model_b"]).fillna(0)
    else:
        print("no data/player_model.parquet, player_model_diff = 0")
        f["player_model_diff"] = 0.0
    for c in ("fullbuy_wr_diff", "fullbuy_wr_ev_diff"):
        if c in f:
            f[c] = f[c].fillna(0)
    # Skip each team's first maps in the data: no history yet, features are all priors.
    return f[f["date"] >= "2023-06-01"].copy()


def main(path):
    f = load(path)
    train = f[f["date"] < VALID_START]
    valid = f[(f["date"] >= VALID_START) & (f["date"] < TEST_START)]
    test = f[f["date"] >= TEST_START]
    print(f"train {len(train)} maps | valid {len(valid)} | test {len(test)} (all of 2026)\n")

    results, rounds, calib = [], {}, None
    for split_name, fit_df, eval_df in (("valid", train, valid), ("test", pd.concat([train, valid]), test)):
        e = eval_df.copy()
        e["p_elo"] = 1 / (1 + 10 ** (-e["elo_k32_diff"] / 400))
        e["p_event_elo"] = 1 / (1 + 10 ** (-e["event_elo_diff"] / 400))
        e["p_glicko"] = 1 / (1 + np.exp(-e["glicko_logit_diff"]))
        for c in ("elo", "event_elo", "glicko"):
            e[f"p_{c}_neutral"] = e[f"p_{c}"]
        names = ["elo", "event_elo", "glicko"]
        for set_name, feats in FEATURE_SETS.items():
            m = mirror(fit_df, feats)
            logit = make_logit().fit(m[feats], m["a_won"])
            gbm = make_gbm().fit(m[feats], m["a_won"])
            if split_name == "valid":
                xgb, rounds[set_name] = fit_xgb(fit_df, feats, eval_df=eval_df)
            else:
                xgb, _ = fit_xgb(fit_df, feats, n_estimators=rounds[set_name])
            neutral = e.copy()
            for c in feats:
                if c.startswith("map_"):
                    neutral[c] = 0.0
            for model_name, model in (("logit", logit), ("gbm", gbm), ("xgb", xgb)):
                col = f"{model_name}_{set_name}"
                e[f"p_{col}"] = symmetric_proba(model, e, feats)
                e[f"p_{col}_neutral"] = symmetric_proba(model, neutral, feats)
                names.append(col)
            if split_name == "test" and set_name == "event":
                imp = pd.Series(xgb.feature_importances_, index=feats).sort_values(ascending=False)
                print("XGBoost (event set) feature importance:\n" + imp.round(3).to_string() + "\n")

        # cheap extras: average the full model with event Elo alone, and a Platt-calibrated logit
        # (calibration fitted on the valid split's predictions, so it only exists for test)
        for suffix in ("", "_neutral"):
            e[f"p_blend{suffix}"] = (e[f"p_event_elo{suffix}"] + e[f"p_logit_event2{suffix}"]) / 2
        names.append("blend")
        logit_of = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        if split_name == "valid":
            x = logit_of(e["p_logit_event2"]).to_numpy().reshape(-1, 1)
            calib = LogisticRegression(C=1e6).fit(x, e["a_won"])
        else:
            for suffix in ("", "_neutral"):
                x = logit_of(e[f"p_logit_event2{suffix}"]).to_numpy().reshape(-1, 1)
                e[f"p_logit_event2_cal{suffix}"] = calib.predict_proba(x)[:, 1]
            names.append("logit_event2_cal")

        s_cache = {}
        for subset, mask in (("all", slice(None)), ("vct", e["event_tier"] == 1)):
            sub = e[mask] if subset == "vct" else e
            for m in names:
                r = score(m, sub["a_won"], sub[f"p_{m}"])
                r.update(split=split_name, subset=subset, level="map"); results.append(r)
                if m not in s_cache:
                    s_cache[m] = series_table(e, f"p_{m}", f"p_{m}_neutral")
                s = s_cache[m] if subset == "all" else s_cache[m][s_cache[m]["event_tier"] == 1]
                r = score(m, s["a_won"], s["p_a"])
                r.update(split=split_name, subset=subset, level="series"); results.append(r)

    print(f"XGBoost rounds picked on valid: {rounds}\n")
    out = pd.DataFrame(results)[["split", "subset", "level", "model", "n", "accuracy", "log_loss", "brier"]]
    for (split, subset, level), g in out.groupby(["split", "subset", "level"], sort=False):
        print(f"--- {split} | {'VCT events only' if subset == 'vct' else 'all events'} | {level}")
        print(g.drop(columns=["split", "subset", "level"]).sort_values("log_loss").round(4).to_string(index=False))
        print()
    best = out[(out["split"] == "test") & (out["subset"] == "all") & (out["level"] == "series")]
    best = best.sort_values("log_loss").iloc[0]
    print(f"best on test series log loss: {best['model']} ({best['log_loss']:.4f}, accuracy {best['accuracy']:.3f})")
    return out


if __name__ == "__main__":
    if "--tune-event" in sys.argv:
        import event_rating
        import players as players_mod
        maps_path = pathlib.Path(sys.argv[1]).with_name("maps_all.parquet")
        event_rating.tune(players_mod.canonical(pd.read_parquet(maps_path)))
    main(sys.argv[1])
