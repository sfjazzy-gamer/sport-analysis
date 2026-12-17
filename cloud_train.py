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

from sa_core import (DATA, DEPLOY, FEATURES, MODELS, OnlineLearner, build_training_frame,
                     clean_num, download_football_data, log, now_utc, read_json, to_online, write_json)

MODEL_FILE = MODELS / "trained_model.joblib"
ONLINE_FILE = MODELS / "online_model.pkl"
STATS_FILE = DATA / "model_stats.json"


def brier_multi(y: np.ndarray, p: np.ndarray) -> float:
    onehot = np.eye(p.shape[1])[y]
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def brier_bin(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def make_xgb(n_classes: int) -> XGBClassifier:
    common = dict(n_estimators=350, max_depth=4, learning_rate=0.035, subsample=0.85, colsample_bytree=0.8,
                  min_child_weight=5, reg_lambda=2.0, tree_method="hist", n_jobs=2, random_state=42)
    if n_classes > 2:
        return XGBClassifier(objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss", **common)
    return XGBClassifier(objective="binary:logistic", eval_metric="logloss", **common)


def calibrated(n_classes: int) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(estimator=make_xgb(n_classes), method="isotonic", cv=3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, default=6)
    ap.add_argument("--reset-online", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    matches = download_football_data(seasons=args.seasons)
    frame, _ = build_training_frame(matches)
    frame = frame[(frame["n_hist_home"] >= 3) & (frame["n_hist_away"] >= 3)].reset_index(drop=True)
    if len(frame) < 2000:
        log.error("Only %d usable matches - not enough to train.", len(frame))
        return 1
    log.info("Training rows: %d (%s to %s)", len(frame), frame["date"].min().date(), frame["date"].max().date())

    X = frame[FEATURES].astype("float64")
    medians = {k: float(v) if not np.isnan(v) else 0.0 for k, v in X.median().items()}
    cut = int(len(frame) * 0.88)
    Xtr, Xte = X.iloc[:cut], X.iloc[cut:]

    targets = {"1x2": ("y_1x2", 3), "o25": ("y_o25", 2), "btts": ("y_btts", 2)}
    metrics = {}
    for name, (col, ncls) in targets.items():
        y = frame[col].to_numpy()
        m = calibrated(ncls).fit(Xtr, y[:cut])
        p = m.predict_proba(Xte)
        yte = y[cut:]
        if ncls == 3:
            mkt = Xte[["mkt_p1", "mkt_px", "mkt_p2"]].to_numpy()
            ok = ~np.isnan(mkt).any(axis=1)
            metrics[name] = {
                "accuracy": clean_num(accuracy_score(yte, p.argmax(1))),
                "log_loss": clean_num(log_loss(yte, p, labels=[0, 1, 2])),
                "brier": clean_num(brier_multi(yte, p)),
                "market_accuracy": clean_num(accuracy_score(yte[ok], mkt[ok].argmax(1))) if ok.any() else None,
                "market_brier": clean_num(brier_multi(yte[ok], mkt[ok])) if ok.any() else None,
                "model_brier_same_rows": clean_num(brier_multi(yte[ok], p[ok])) if ok.any() else None,
            }
        else:
            p1 = p[:, 1]
            metrics[name] = {"accuracy": clean_num(accuracy_score(yte, (p1 >= 0.5).astype(int))),
                             "log_loss": clean_num(log_loss(yte, p1, labels=[0, 1])),
                             "brier": clean_num(brier_bin(yte, p1)),
                             "base_rate": clean_num(yte.mean())}
        log.info("Hold-out %s: %s", name, metrics[name])

    # Final models on all rows
    final = {}
    for name, (col, ncls) in targets.items():
        final[name] = calibrated(ncls).fit(X, frame[col].to_numpy())
    joblib.dump({"models": final, "features": FEATURES, "medians": medians,
                 "trained_at": now_utc().isoformat(timespec="minutes"), "rows": len(frame),
                 "holdout": metrics}, MODEL_FILE, compress=3)
    log.info("Saved %s", MODEL_FILE)

    # Online learner: create once, warm on the most recent history
    if args.reset_online or not ONLINE_FILE.exists():
        ol = OnlineLearner()
        warm = frame.tail(8000)
        for r in warm.itertuples(index=False):
            x = to_online({k: getattr(r, k) for k in FEATURES}, medians)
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
