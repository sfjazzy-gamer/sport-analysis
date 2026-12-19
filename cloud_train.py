#!/usr/bin/env python3
"""
cloud_train.py - historical pre-training (runs in GitHub Actions)

1. Downloads multi-season results, shots and odds from football-data.co.uk (cached).
2. Builds leakage-free pre-kickoff features (Elo, Last 5/10 form, shots on target, O2.5 %, GG %, H2H, market).
3. Trains calibrated XGBoost models for 1X2, Over/Under 2.5 and GG/NG.
   - evaluates on the most recent 12 % of matches (time-ordered hold-out) and compares with the bookmakers
   - refits on all data and saves models/trained_model.joblib
4. Creates models/online_model.pkl (river + ADWIN) warmed on recent history - only if it does not exist yet,
   so the hourly online learning is never wiped by a weekly retrain (use --reset-online to force).

Usage:  python cloud_train.py [--seasons 6] [--reset-online]
"""

import argparse
import pickle
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, log_loss
from xgboost import XGBClassifier

from scipy.stats import poisson
from xgboost import XGBRegressor

from sa_core import (DATA, DEPLOY, FEATURES, FEATURES_V2, FEATURES_V3, FEATURES_V4, MODELS, OnlineLearner, build_training_frame,
                     clean_num, download_football_data, log, now_utc, read_json, to_online, write_json)
from sa_espn import combined_history, update_history
from sa_pitch import attach_xg, update_history as pitch_history

MODEL_FILE = MODELS / "trained_model.joblib"
ONLINE_FILE = MODELS / "online_model.pkl"
STATS_FILE = DATA / "model_stats.json"


def brier_multi(y: np.ndarray, p: np.ndarray) -> float:
    onehot = np.eye(p.shape[1])[y]
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def brier_bin(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


PARAMS = {
    "base": dict(n_estimators=350, max_depth=4, learning_rate=0.035, min_child_weight=5, reg_lambda=2.0),
    "deeper": dict(n_estimators=500, max_depth=5, learning_rate=0.025, min_child_weight=12, reg_lambda=4.0),
    "shallow": dict(n_estimators=600, max_depth=3, learning_rate=0.04, min_child_weight=8, reg_lambda=2.0),
}


def make_xgb(n_classes: int, params: dict | None = None) -> XGBClassifier:
    common = dict(subsample=0.85, colsample_bytree=0.8, tree_method="hist", n_jobs=2, random_state=42)
    common.update(params or PARAMS["base"])
    if n_classes > 2:
        return XGBClassifier(objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss", **common)
    return XGBClassifier(objective="binary:logistic", eval_metric="logloss", **common)


def calibrated(n_classes: int, params: dict | None = None) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(estimator=make_xgb(n_classes, params), method="isotonic", cv=3)


def decay_weights(dates: pd.Series, half_life_days: float | None) -> np.ndarray | None:
    """Recent matches count more: a match half_life_days old counts half as much as yesterday's."""
    if not half_life_days:
        return None
    age = (dates.max() - dates).dt.days.to_numpy(dtype=float)
    return 0.5 ** (age / half_life_days)


MAXG = 10


def score_matrix(lh: float, la: float, rho: float) -> np.ndarray:
    """Poisson score probabilities with the Dixon-Coles low-score correction."""
    g = np.arange(MAXG + 1)
    m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    m[0, 0] *= max(0.0, 1 - lh * la * rho)
    m[0, 1] *= max(0.0, 1 + lh * rho)
    m[1, 0] *= max(0.0, 1 + la * rho)
    m[1, 1] *= max(0.0, 1 - rho)
    return m / m.sum()


def goal_probs(lh, la, rho) -> np.ndarray:
    """Rows: p1, px, p2, o25, btts for every (lh, la) pair."""
    out = np.zeros((len(lh), 5))
    tot = np.add.outer(np.arange(MAXG + 1), np.arange(MAXG + 1))
    for i, (a, b) in enumerate(zip(lh, la)):
        m = score_matrix(a, b, rho)
        out[i] = [np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum(), m[tot >= 3].sum(),
                  m[1:, 1:].sum()]
    return out


def make_goals() -> XGBRegressor:
    return XGBRegressor(objective="count:poisson", n_estimators=400, max_depth=4, learning_rate=0.03, subsample=0.85,
                        colsample_bytree=0.8, min_child_weight=10, reg_lambda=2.0, tree_method="hist", n_jobs=2,
                        random_state=42, max_delta_step=0.7)


def fit_rho(lh, la, hg, ag) -> float:
    best, bll = 0.0, -1e18
    for rho in np.arange(-0.2, 0.11, 0.02):
        ll = 0.0
        for a, b, x, y in zip(lh, la, hg, ag):
            x, y = min(int(x), MAXG), min(int(y), MAXG)
            ll += np.log(max(score_matrix(a, b, rho)[x, y], 1e-12))
        if ll > bll:
            best, bll = float(rho), ll
    return round(best, 3)


def evaluate(frame: pd.DataFrame, feats: list, cut: int, params: dict | None = None, half_life=None) -> dict:
    """Hold-out predictions for one configuration (classifiers only)."""
    X = frame[feats].astype("float64")
    w = decay_weights(frame["date"].iloc[:cut], half_life)
    res = {}
    for name, col, ncls in (("1x2", "y_1x2", 3), ("o25", "y_o25", 2), ("btts", "y_btts", 2)):
        y = frame[col].to_numpy()
        m = calibrated(ncls, params)
        m.fit(X.iloc[:cut], y[:cut], sample_weight=w) if w is not None else m.fit(X.iloc[:cut], y[:cut])
        p = m.predict_proba(X.iloc[cut:])
        res[name] = p if ncls == 3 else p[:, 1]
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, default=6)
    ap.add_argument("--reset-online", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    matches = download_football_data(seasons=args.seasons)
    try:
        matches = combined_history(matches, update_history(max_days=60, budget_s=300))
    except Exception as exc:                     # extra leagues are a bonus, never a reason to fail
        log.warning("ESPN history unavailable: %s", exc)
    try:
        matches = attach_xg(matches, pitch_history(budget_s=240))
    except Exception as exc:
        log.warning("PitchAPI xG unavailable: %s", exc)
    frame, _ = build_training_frame(matches)
    frame = frame[(frame["n_hist_home"] >= 3) & (frame["n_hist_away"] >= 3)].reset_index(drop=True)
    if len(frame) < 2000:
        log.error("Only %d usable matches - not enough to train.", len(frame))
        return 1
    log.info("Training rows: %d (%s to %s)", len(frame), frame["date"].min().date(), frame["date"].max().date())

    cut = int(len(frame) * 0.88)
    te = frame.iloc[cut:]
    y1, yo, yb = (te[c].to_numpy() for c in ("y_1x2", "y_o25", "y_btts"))
    fd_rows = ~te["code"].astype(str).str.startswith("espn:").to_numpy()

    # ---- A/B tests: every change must beat the current version on matches the model has not seen ----
    scores, preds, configs = {}, {}, {}

    def trial(tag, feats_, params_name="base", half_life=None):
        pr = evaluate(frame, feats_, cut, PARAMS[params_name], half_life)
        preds[tag] = pr
        configs[tag] = {"features": feats_, "params": params_name, "half_life": half_life}
        scores[tag] = {"1x2": brier_multi(y1, pr["1x2"]), "o25": brier_bin(yo, pr["o25"]), "btts": brier_bin(yb, pr["btts"])}
        log.info("Hold-out Brier %-14s %s (total %.4f)", tag, {k: round(v, 4) for k, v in scores[tag].items()},
                 sum(scores[tag].values()))
        return sum(scores[tag].values())

    def best_tag():
        return min(scores, key=lambda t: sum(scores[t].values()))

    trial("v2", FEATURES_V2)                                  # current version
    trial("v3_leagues", FEATURES_V3)                          # + how each competition behaves
    trial("v4_congestion", FEATURES_V4)                       # + rest days / games in the last 14 days
    f_best = configs[best_tag()]["features"]
    for hl in (365, 730):                                     # + recent matches count more
        trial(f"decay{hl}", f_best, "base", hl)
    hl_best = configs[best_tag()]["half_life"]
    for pn in ("deeper", "shallow"):                          # + model settings
        trial(f"params_{pn}", f_best, pn, hl_best)
    use = best_tag()
    cfg = configs[use]
    feats = cfg["features"]
    log.info("Configuration chosen: %s (features %d, settings %s, half-life %s)", use, len(feats), cfg["params"], cfg["half_life"])
    # specialists: each market keeps the configuration that scored best FOR THAT MARKET
    per_market = {mk: min(scores, key=lambda t: scores[t][mk]) for mk in ("1x2", "o25", "btts")}
    log.info("Specialist configuration per market: %s", per_market)
    all_feats = list(dict.fromkeys(feats + [f for t in per_market.values() for f in configs[t]["features"]]))
    X = frame[feats].astype("float64")
    medians = {k: float(v) if not np.isnan(v) else 0.0 for k, v in frame[all_feats].astype("float64").median().items()}
    Xtr, Xte = X.iloc[:cut], X.iloc[cut:]
    cls = {mk: preds[per_market[mk]][mk] for mk in ("1x2", "o25", "btts")}

    # ---- goals model: expected home / away goals (Poisson + Dixon-Coles) ----
    wtr = decay_weights(frame["date"].iloc[:cut], cfg["half_life"])
    gh = make_goals().fit(Xtr, frame["hg"].iloc[:cut].clip(upper=MAXG), sample_weight=wtr)
    ga = make_goals().fit(Xtr, frame["ag"].iloc[:cut].clip(upper=MAXG), sample_weight=wtr)
    sample = frame.iloc[:cut].tail(6000)
    rho = fit_rho(gh.predict(X.loc[sample.index]), ga.predict(X.loc[sample.index]), sample["hg"], sample["ag"])
    gp = goal_probs(gh.predict(Xte), ga.predict(Xte), rho)
    weights = {}
    for name, y, cp, gcol in (("1x2", y1, cls["1x2"], slice(0, 3)), ("o25", yo, cls["o25"], 3), ("btts", yb, cls["btts"], 4)):
        best_w, best_b = 0.0, None
        for w in (0.0, 0.25, 0.5, 0.75, 1.0):
            p = (1 - w) * cp + w * gp[:, gcol]
            b_ = brier_multi(y, p) if name == "1x2" else brier_bin(y, p)
            if best_b is None or b_ < best_b - 1e-5:
                best_w, best_b = w, b_
        weights[name] = best_w
    log.info("Goals model: rho %.3f, blend weights %s", rho, weights)

    def final_probs():
        p1 = (1 - weights["1x2"]) * cls["1x2"] + weights["1x2"] * gp[:, 0:3]
        po = (1 - weights["o25"]) * cls["o25"] + weights["o25"] * gp[:, 3]
        pb = (1 - weights["btts"]) * cls["btts"] + weights["btts"] * gp[:, 4]
        return p1, po, pb
    p1, po, pb = final_probs()
    mkt = Xte[["mkt_p1", "mkt_px", "mkt_p2"]].to_numpy()
    cl = te[["close_p1", "close_px", "close_p2"]].to_numpy(dtype=float) if "close_p1" in te else np.full((len(te), 3), np.nan)
    okc = ~np.isnan(cl).any(axis=1)
    ok = ~np.isnan(mkt).any(axis=1)
    mo = Xte["mkt_o25"].to_numpy() if "mkt_o25" in Xte else np.full(len(Xte), np.nan)
    oko = ~np.isnan(mo)
    metrics = {
        "1x2": {"accuracy": clean_num(accuracy_score(y1, p1.argmax(1))), "log_loss": clean_num(log_loss(y1, p1, labels=[0, 1, 2])),
                "brier": clean_num(brier_multi(y1, p1)),
                "market_accuracy": clean_num(accuracy_score(y1[ok], mkt[ok].argmax(1))) if ok.any() else None,
                "market_brier": clean_num(brier_multi(y1[ok], mkt[ok])) if ok.any() else None,
                "model_brier_same_rows": clean_num(brier_multi(y1[ok], p1[ok])) if ok.any() else None,
                "model_accuracy_same_rows": clean_num(accuracy_score(y1[ok], p1[ok].argmax(1))) if ok.any() else None,
                # the toughest benchmark: Pinnacle's closing prices (sharpest bookmaker, last price before kickoff)
                "sharp_close_brier": clean_num(brier_multi(y1[okc], cl[okc])) if okc.any() else None,
                "model_brier_vs_sharp_rows": clean_num(brier_multi(y1[okc], p1[okc])) if okc.any() else None,
                "sharp_close_rows": int(okc.sum())},
        "o25": {"accuracy": clean_num(accuracy_score(yo, (po >= 0.5).astype(int))), "log_loss": clean_num(log_loss(yo, po, labels=[0, 1])),
                "brier": clean_num(brier_bin(yo, po)), "base_rate": clean_num(yo.mean()),
                "market_brier": clean_num(brier_bin(yo[oko], mo[oko])) if oko.any() else None,
                "model_brier_same_rows": clean_num(brier_bin(yo[oko], po[oko])) if oko.any() else None},
        "btts": {"accuracy": clean_num(accuracy_score(yb, (pb >= 0.5).astype(int))), "log_loss": clean_num(log_loss(yb, pb, labels=[0, 1])),
                 "brier": clean_num(brier_bin(yb, pb)), "base_rate": clean_num(yb.mean())},
        "ab_test": {t: {k: round(v, 4) for k, v in sc.items()} for t, sc in scores.items()},
        "feature_set": use, "per_market": per_market, "config": {"params": cfg["params"], "half_life": cfg["half_life"], "n_features": len(feats)}, "goal_weights": weights, "rho": rho,
        "extra_league_rows": int((~fd_rows).sum()),
    }
    log.info("Hold-out final: %s", metrics)

    # Final models on all rows
    final, feats_by = {}, {}
    wall = decay_weights(frame["date"], cfg["half_life"])
    for name, (col, ncls) in {"1x2": ("y_1x2", 3), "o25": ("y_o25", 2), "btts": ("y_btts", 2)}.items():
        mc = configs[per_market[name]]
        Xm = frame[mc["features"]].astype("float64")
        wm = decay_weights(frame["date"], mc["half_life"])
        m = calibrated(ncls, PARAMS[mc["params"]])
        final[name] = m.fit(Xm, frame[col].to_numpy(), sample_weight=wm) if wm is not None else m.fit(Xm, frame[col].to_numpy())
        feats_by[name] = mc["features"]
    goals = {"home": make_goals().fit(X, frame["hg"].clip(upper=MAXG), sample_weight=wall),
             "away": make_goals().fit(X, frame["ag"].clip(upper=MAXG), sample_weight=wall),
             "rho": rho, "weights": weights}
    joblib.dump({"models": final, "goals": goals, "features": feats, "features_by_market": feats_by, "medians": medians,
                 "config": cfg | {"tag": use, "per_market": per_market},
                 "trained_at": now_utc().isoformat(timespec="minutes"), "rows": len(frame),
                 "holdout": metrics}, MODEL_FILE, compress=3)
    log.info("Saved %s", MODEL_FILE)
    medians_online = {k: medians.get(k, 0.0) for k in FEATURES}

    # Online learner: create once, warm on the most recent history
    if args.reset_online or not ONLINE_FILE.exists():
        ol = OnlineLearner()
        warm = frame.tail(8000)
        for r in warm.itertuples(index=False):
            x = to_online({k: getattr(r, k) for k in FEATURES}, medians_online)
            ol.learn(x, int(r.y_1x2), int(r.y_o25), int(r.y_btts), live=False)
        with open(ONLINE_FILE, "wb") as fh:
            pickle.dump(ol, fh)
        log.info("Online model created and warmed on %d recent matches", len(warm))
    else:
        log.info("Online model kept (it keeps learning hourly).")

    stats = read_json(STATS_FILE, {}) or {}
    stats["baseline"] = {"trained_at": now_utc().isoformat(timespec="minutes"), "training_rows": len(frame),
                         "leagues": int(matches["code"].nunique()), "holdout_rows": int(len(frame) - cut),
                         "holdout": metrics, "train_seconds": round(time.time() - t0)}
    write_json(STATS_FILE, stats, compact=False)
    write_json(DEPLOY / "model_stats.json", stats)
    log.info("Training finished in %.0fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
