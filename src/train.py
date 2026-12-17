"""Train one LightGBM failure classifier per horizon and save a single model bundle.

Target for horizon H:  y = 1  if a GPU failure incident starts within (t, t+H] minutes.
Split: by TIME (60 / 20 / 20) with an embargo so no label window crosses a boundary.
Leakage: label, xid and any job-time column are NOT features.
"""
from __future__ import annotations

import json
import logging
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from . import config as C
from . import features as F
from .data_loader import load_telemetry

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")


def _prepare(df: pd.DataFrame):
    raw_step = F.infer_step(df)
    step = max(raw_step, C.MIN_STEP_SECONDS)
    if step != raw_step or not F.is_regular(df, step):
        log.info("Cadence %ss, irregular or too fine -> resampling to %ss grid", raw_step, step)
        df = F.regularize(df, step)
    df = df.sort_values(["hostname", "timestamp"]).reset_index(drop=True)
    df = F.add_signals(df)
    X = F.build_features(df, step)
    events = F.failure_events(df)
    ttf = F.minutes_to_next_failure(df, events)
    return df, X, events, ttf, step


def _best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[int(np.argmax(f1[:-1]))])


def _event_metrics(df_te, p, thr, events, t_start):
    """Per failure incident: was an alert raised in the 6 h before it, and how early?"""
    lb = np.timedelta64(C.LEAD_LOOKBACK_MIN, "m")
    d = pd.DataFrame({"h": df_te["hostname"].to_numpy(), "t": df_te["timestamp"].to_numpy(),
                      "alert": p >= thr})
    byhost = {h: g for h, g in d.groupby("h", sort=False)}
    n = det = 0
    leads = []
    for host, ev in events.items():
        g = byhost.get(host)
        if g is None:
            continue
        for e in ev:
            if e < t_start:
                continue
            w = g[(g["t"] >= e - lb) & (g["t"] < e)]
            if w.empty:
                continue
            n += 1
            a = w[w["alert"]]
            if len(a):
                det += 1
                leads.append((e - a["t"].min()) / np.timedelta64(1, "m"))
    return {"failure_events_in_test": n, "events_detected": det,
            "event_recall": round(det / n, 3) if n else None,
            "mean_lead_time_min": round(float(np.mean(leads)), 1) if leads else None}


def run_training(data_path, out_path: Path = C.MODEL_PATH, colmap=None,
                 horizons=None, seed: int = C.SEED, sanity: bool = True) -> dict:
    horizons = sorted(horizons or C.HORIZONS_MIN)
    if horizons[0] < C.MIN_HORIZON_MIN:
        raise ValueError(f"Minimum horizon is {C.MIN_HORIZON_MIN} min")

    df = load_telemetry(data_path, colmap)
    log.info("Loaded %d rows, %d hosts", len(df), df["hostname"].nunique())
    df, X, events, ttf, step = _prepare(df)
    log.info("Cadence %ss | failure incidents: %d on %d hosts",
             step, sum(len(v) for v in events.values()), len(events))

    ts = df["timestamp"]
    t60, t80 = ts.quantile([C.TRAIN_FRAC, C.TRAIN_FRAC + C.VAL_FRAC])
    emb = pd.Timedelta(minutes=horizons[-1])
    # healthy rows only: no failure label AND no other XID error firing (those are neither healthy nor target)
    valid = ((df["label"] == 0) & df["xid"].isna()).to_numpy() & X["core_mean__mean_l"].notna().to_numpy()
    tr = valid & (ts < t60 - emb).to_numpy()
    va = valid & ((ts >= t60) & (ts < t80 - emb)).to_numpy()
    te = valid & (ts >= t80).to_numpy()

    rng = np.random.default_rng(seed)
    bundle = {"version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
              "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "step_seconds": step, "feature_names": list(X.columns), "horizons": horizons,
              "models": {}, "thresholds": {}, "seed": seed,
              "failure_xids": sorted(C.FAILURE_XIDS) if C.FAILURE_XIDS else "all",
              "split": {"train_end": str(t60), "val_end": str(t80)}}
    metrics = {"rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
               "step_seconds": step, "horizons": {}}
    xid_counts = df.loc[df["label"] > 0, "xid"].value_counts().to_dict()
    metrics["failure_xid_counts"] = {str(int(k)): int(v) for k, v in xid_counts.items()}
    importance = None

    for H in horizons:
        y = (ttf <= H).astype(np.int8)
        ytr, yva, yte = y[tr], y[va], y[te]
        if yva.sum() < 3 or yte.sum() < 1 or ytr.sum() < 10:
            raise RuntimeError(f"H={H}: too few positives (train {ytr.sum()}, val {yva.sum()}, "
                               f"test {yte.sum()}). Need more failure windows in each time split.")
        # keep all positives, thin out the (near-duplicate) healthy rows
        idx = np.flatnonzero(tr)
        keep = (y[idx] == 1) | (np.arange(len(idx)) % C.NEG_STRIDE == 0)
        Xtr, ytr_s = X.iloc[idx[keep]], y[idx[keep]]
        spw = float(min((ytr_s == 0).sum() / max(ytr_s.sum(), 1), 20.0))
        params = dict(n_estimators=600, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                      scale_pos_weight=spw, metric="average_precision", random_state=seed,
                      n_jobs=-1, verbose=-1)
        clf = lgb.LGBMClassifier(**params)
        clf.fit(Xtr, ytr_s, eval_set=[(X[va], yva)],
                callbacks=[lgb.early_stopping(40, first_metric_only=True, verbose=False)])
        pva = clf.predict_proba(X[va])[:, 1]
        thr = _best_threshold(yva, pva)
        pte = clf.predict_proba(X[te])[:, 1]
        pred = pte >= thr
        tp = int((pred & (yte == 1)).sum()); fp = int((pred & (yte == 0)).sum())
        fn = int((~pred & (yte == 1)).sum())
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        m = {"threshold": round(thr, 4), "best_iteration": int(clf.best_iteration_ or params["n_estimators"]),
             "test_positive_rate": round(float(yte.mean()), 5),
             "pr_auc": round(float(average_precision_score(yte, pte)), 4),
             "roc_auc": round(float(roc_auc_score(yte, pte)), 4),
             "precision": round(prec, 4), "recall": round(rec, 4),
             "f1": round(2 * prec * rec / max(prec + rec, 1e-12), 4),
             **_event_metrics(df[te], pte, thr, events, t80)}
        base = float(yte.mean())
        m["skill_ratio"] = round(m["pr_auc"] / max(base, 1e-9), 2)      # 1.0 = no better than chance
        m["usable"] = bool(m["pr_auc"] >= 2 * base and m["roc_auc"] >= 0.65)
        if not m["usable"]:
            log.warning("H=%d: model has NO real predictive skill (PR-AUC %.4f vs base rate %.4f, ROC-AUC %.2f). "
                        "Its alerts are noise - do not trust it.", H, m["pr_auc"], base, m["roc_auc"])
        if sanity:  # shuffled labels must collapse to ~ prevalence
            sh = lgb.LGBMClassifier(**{**params, "n_estimators": 100, "metric": "None"})
            sh.fit(Xtr, rng.permutation(ytr_s))
            m["sanity_shuffled_pr_auc"] = round(float(average_precision_score(
                yte, sh.predict_proba(X[te])[:, 1])), 4)
        metrics["horizons"][str(H)] = m
        bundle["models"][H] = clf
        bundle["thresholds"][H] = thr
        bundle.setdefault("usable", {})[H] = m["usable"]
        log.info("H=%d min  PR-AUC=%.3f  P=%.2f R=%.2f  %s", H, m["pr_auc"], prec, rec,
                 {k: m[k] for k in ("event_recall", "mean_lead_time_min")})
        if importance is None:
            importance = pd.Series(clf.booster_.feature_importance("gain"), index=X.columns
                                   ).sort_values(ascending=False)

    bundle["metrics"] = metrics
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    (out_path.parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
    importance.head(30).rename("gain").to_csv(out_path.parent / "feature_importance.csv")
    log.info("Saved %s", out_path)
    return metrics
