"""Honest test on shards the model never saw.  Thresholds come from TRAINING (out-of-fold) only.

    python -m src.lmid_cli train   --data LMID/open_train --shards 1-24
    python -m src.lmid_cli holdout --data LMID/open_train --shards 25-30
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import lmid


def _server_auc_ci(score, y, g, n=200, seed=0):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(g)
    idx = [np.where(codes == i)[0] for i in range(len(uniq))]
    out = []
    for _ in range(n):
        ii = np.concatenate([idx[p] for p in rng.integers(0, len(uniq), len(uniq))])
        if 0 < y[ii].sum() < len(ii):
            out.append(roc_auc_score(y[ii], score[ii]))
    return [float(v) for v in np.percentile(out, [5, 95])]


def run(data, shards, bundle="outputs/lmid_bundle.joblib", cache="lmid_feats", out="outputs/lmid_holdout.json",
        train_ids_from=None):
    from sklearn.metrics import average_precision_score, roc_auc_score
    pred = lmid.RiskPredictor.load(bundle)
    files = lmid.shard_files(data, shards)
    if not files:
        raise SystemExit("no hold-out shards found")
    cache_dir = Path(cache)
    full = pd.concat([lmid.shard_features(f, pred.top, cache_dir) for f in files], ignore_index=True)
    df, X = full[lmid.META].copy(), full.drop(columns=lmid.META)
    df["label_key"] = pd.to_numeric(df["label_key"], errors="coerce").fillna(0).astype(int)

    overlap = 0
    if train_ids_from:
        tr_files = lmid.shard_files(data, train_ids_from)
        import pyarrow.parquet as pq
        tr_ids = set()
        for f in tr_files:
            tr_ids |= set(pq.read_table(f, columns=["nc_ip_id"]).column(0).to_pylist())
        bad = df.nc_ip_id.isin(tr_ids)
        overlap = int(df.loc[bad, "nc_ip_id"].nunique())
        print(f"servers present in BOTH training and hold-out shards: {overlap} -> {int(bad.sum())} hold-out samples removed")
        df, X = df[~bad].reset_index(drop=True), X[~bad.to_numpy()].reset_index(drop=True)

    y, g = df.label_key.to_numpy(), df.nc_ip_id.to_numpy()
    if y.sum() == 0 or y.sum() == len(y):
        raise SystemExit("hold-out has no failing (or no healthy) samples after the overlap filter - choose other shards")
    n_fail = int(df.loc[df.label_key == 1, "nc_ip_id"].nunique())
    s = pred.model.predict_proba(X[pred.names])[:, 1]
    base = float(y.mean())
    roc, pr = float(roc_auc_score(y, s)), float(average_precision_score(y, s))
    t = pd.DataFrame({"g": g, "s": s, "y": y}).groupby("g").agg(s=("s", "mean"), y=("y", "max"))
    res = dict(shards=[Path(f).name for f in files], n_samples=int(len(df)), n_servers=int(df.nc_ip_id.nunique()),
               n_failing_servers=n_fail, n_positive_samples=int(y.sum()), base_rate=base, roc_auc=roc, pr_auc=pr,
               pr_ratio=pr / base, server_level_roc_auc=float(roc_auc_score(t.y, t.s)),
               roc_auc_ci90_resampling_servers=_server_auc_ci(s, y, g), servers_overlapping_training=overlap,
               thresholds_from="training out-of-fold scores (never tuned on the hold-out)", levels={})
    failing = df.loc[df.label_key == 1, "nc_ip_id"].unique()
    for name in ("watch", "alert", "shutdown"):
        th = pred.th[name]
        if th is None:
            res["levels"][name] = None
            continue
        flag = s >= th
        tp = int((flag & (y == 1)).sum())
        srv_hit = int(pd.Series(flag, index=g)[pd.Series(g).isin(failing).to_numpy()].groupby(level=0).max().sum()) if n_fail else 0
        res["levels"][name] = dict(threshold=float(th), flagged_fraction=float(flag.mean()),
                                   precision=tp / max(int(flag.sum()), 1), recall=tp / max(int(y.sum()), 1),
                                   failing_servers_flagged=srv_hit, failing_servers_total=n_fail)
    Path(out).parent.mkdir(exist_ok=True, parents=True)
    Path(out).write_text(json.dumps(res, indent=1))
    lo, hi = res["roc_auc_ci90_resampling_servers"]
    print(f"\nHOLD-OUT ({len(files)} shards, {res['n_samples']:,} samples, {n_fail} failing servers)")
    print(f"ROC-AUC {roc:.3f} (90% interval {lo:.3f}-{hi:.3f}) | server-level {res['server_level_roc_auc']:.3f} | "
          f"PR-AUC {pr:.3f} vs base {base:.4f} ({pr / base:.1f}x)")
    cv = pred.b["metrics"]
    print(f"cross-validation on training said: ROC-AUC {cv['roc_auc']:.3f}, server-level {cv['server_level_roc_auc']:.3f}")
    print(f"\n{'level':<9}{'flags':>8}{'precision':>11}{'recall':>9}   failing servers caught   (training CV precision/recall)")
    for name, L in res["levels"].items():
        if L is None:
            print(f"{name:<9} no threshold (precision never reached 50% in training)")
            continue
        c = cv["thresholds"][f"at_{name}"]
        print(f"{name:<9}{L['flagged_fraction'] * 100:>7.1f}%{L['precision'] * 100:>10.1f}%{L['recall'] * 100:>8.1f}%"
              f"   {L['failing_servers_flagged']}/{L['failing_servers_total']}"
              f"                   ({c['precision'] * 100:.1f}% / {c['recall'] * 100:.1f}%)")
    print(f"\nsaved {out}")
    return res


def _evaluate(s, y, g, th, cv_th, title, out, extra=None):
    from sklearn.metrics import average_precision_score, roc_auc_score
    base = float(y.mean())
    roc, pr = float(roc_auc_score(y, s)), float(average_precision_score(y, s))
    t = pd.DataFrame({"g": g, "s": s, "y": y}).groupby("g").agg(s=("s", "mean"), y=("y", "max"))
    failing = set(t.index[t.y == 1])
    res = dict(n_samples=int(len(y)), n_servers=int(len(t)), n_failing_servers=len(failing), n_positive_samples=int(y.sum()),
               base_rate=base, roc_auc=roc, pr_auc=pr, pr_ratio=pr / base, server_level_roc_auc=float(roc_auc_score(t.y, t.s)),
               roc_auc_ci90_resampling_servers=_server_auc_ci(s, y, g), levels={}, **(extra or {}))
    isf = pd.Series(g).isin(failing).to_numpy()
    for name in ("watch", "alert", "shutdown"):
        if th[name] is None:
            res["levels"][name] = None
            continue
        flag = s >= th[name]
        tp = int((flag & (y == 1)).sum())
        hit = int(pd.Series(flag[isf], index=g[isf]).groupby(level=0).max().sum())
        res["levels"][name] = dict(threshold=float(th[name]), flagged_fraction=float(flag.mean()),
                                   precision=tp / max(int(flag.sum()), 1), recall=tp / max(int(y.sum()), 1),
                                   failing_servers_flagged=hit, failing_servers_total=len(failing))
    Path(out).parent.mkdir(exist_ok=True, parents=True)
    Path(out).write_text(json.dumps(res, indent=1))
    lo, hi = res["roc_auc_ci90_resampling_servers"]
    print(f"\n{title}: {res['n_samples']:,} samples, {res['n_servers']:,} servers, {len(failing)} failing servers")
    print(f"ROC-AUC {roc:.3f} (90% interval {lo:.3f}-{hi:.3f}) | server-level {res['server_level_roc_auc']:.3f} | "
          f"PR-AUC {pr:.3f} vs base {base:.4f} ({pr / base:.1f}x)")
    print(f"\n{'level':<9}{'flags':>8}{'precision':>11}{'recall':>9}   failing servers caught   (training CV precision/recall)")
    for name, L in res["levels"].items():
        if L is None:
            print(f"{name:<9} no threshold (precision never reached 50% in training)")
            continue
        c = cv_th[f"at_{name}"]
        cs = f"({c['precision'] * 100:.1f}% / {c['recall'] * 100:.1f}%)" if c else ""
        print(f"{name:<9}{L['flagged_fraction'] * 100:>7.1f}%{L['precision'] * 100:>10.1f}%{L['recall'] * 100:>8.1f}%"
              f"   {L['failing_servers_flagged']}/{L['failing_servers_total']}                   {cs}")
    print(f"\nsaved {out}")
    return res


def run_by_server(data, shards, frac=0.2, seed=7, cache="lmid_feats", out="outputs/lmid_holdout_by_server.json"):
    """Hold out a random, stratified set of SERVERS (all their samples, from every shard). The model and its thresholds
    are built only on the other servers (own cross-validation), then scored once on the held-out servers."""
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedGroupKFold
    cache_dir = Path(cache)
    files = lmid.shard_files_or_cache(data, shards, cache_dir)
    if not files:
        raise SystemExit(f"no parquet files found in {data} and no cached features in {cache}")
    top = lmid.get_top_codes(files, cache_dir)
    full = pd.concat([lmid.shard_features(f, top, cache_dir) for f in files], ignore_index=True)
    df, X = full[lmid.META].copy(), full.drop(columns=lmid.META)
    df["label_key"] = pd.to_numeric(df["label_key"], errors="coerce").fillna(0).astype(int)
    srv = df.groupby("nc_ip_id").label_key.max()
    rng = np.random.default_rng(seed)
    te_srv = set()
    for grp in (srv[srv == 1].index.to_numpy(), srv[srv == 0].index.to_numpy()):
        te_srv |= set(rng.choice(grp, int(round(len(grp) * frac)), replace=False))
    te = df.nc_ip_id.isin(te_srv).to_numpy()
    y, g = df.label_key.to_numpy(), df.nc_ip_id.to_numpy()
    Xtr, ytr, gtr = X[~te].reset_index(drop=True), y[~te], g[~te]
    print(f"train: {len(ytr):,} samples / {len(set(gtr)):,} servers ({int(srv[~srv.index.isin(te_srv)].sum())} failing) | "
          f"hold-out: {int(te.sum()):,} samples / {len(te_srv):,} servers ({int(srv[srv.index.isin(te_srv)].sum())} failing); "
          f"no server is on both sides")
    oof = np.full(len(ytr), np.nan)
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(Xtr, ytr, gtr):
        oof[va] = lgb.LGBMClassifier(**lmid.PARAMS).fit(Xtr.iloc[tr], ytr[tr]).predict_proba(Xtr.iloc[va])[:, 1]
    th = lmid.pick_thresholds(ytr, oof)
    final = lgb.LGBMClassifier(**lmid.PARAMS).fit(Xtr, ytr)
    s = final.predict_proba(X[te].reset_index(drop=True))[:, 1]
    from sklearn.metrics import roc_auc_score
    print(f"training cross-validation (on the training servers only): ROC-AUC {roc_auc_score(ytr, oof):.3f}")
    return _evaluate(s, y[te], g[te], th, th, "SERVER HOLD-OUT", out,
                     extra=dict(holdout_server_fraction=frac, seed=seed, shards=[Path(f).name for f in files],
                                thresholds_from="training servers' out-of-fold scores only"))
