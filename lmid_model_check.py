"""Does LMID contain a learnable warning? Server-grouped cross-validation on one or more shards (low memory, results cached per shard).

    python lmid_model_check.py LMID/open_train                 (all shards in the folder)
    python lmid_model_check.py LMID/open_train --shards 1 2 3  (only these)
    python lmid_model_check.py LMID/open_train/1.parquet

Each sample = one day of telemetry from one server. We turn every series into a few numbers (mean, std,
min, max, last value, recent trend), add the exception-log counts, then train on some SERVERS and test on
other SERVERS (a server never appears on both sides), because times are anonymised and cannot be split by date.
"""
import argparse
import glob
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
import lightgbm as lgb
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")
SENSORS = ["cpu_load1", "cpu_load5", "cpu_load15", "nic_down_cnt", "runq", "cpu_not_idle", "cpu_iowait", "cpu_system",
           "cpu_user", "cpu_steal", "cpu_nice", "mem_free", "mem_available_rate", "mem_swap_cached", "mem_swap_free",
           "mem_active", "mem_writeback", "mem_slab_size", "mem_sunreclaim", "mem_hardware_corrupted",
           "mem_hugepages_free", "mem_hugepages_rsvd", "disk_util", "disk_bps", "disk_iops", "disk_await", "disk_qu",
           "disk_rq", "disk_svctm", "hardware_cpu_power", "hardware_mem_power", "hardware_psu_power",
           "hardware_total_power", "hardware_cpu1_temp", "hardware_cpu2_temp", "hardware_mem1_temp",
           "hardware_mem2_temp"]


def parse(s):
    if not isinstance(s, str) or not s:
        return np.array([np.nan])
    try:                                              # fast C parser; fails loudly on odd tokens
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            a = np.fromstring(s, sep=",")
        if len(a) == s.count(",") + 1:
            return a
    except Exception:
        pass
    return np.array([float(x) if x.strip() not in ("", "None", "null", "nan") else np.nan for x in s.split(",")])


def series_feats(a):
    a = a[np.isfinite(a)] if np.isfinite(a).any() else np.array([np.nan])
    if len(a) < 5:
        return [np.nan] * 6
    k = max(2, len(a) // 10)
    return [a.mean(), a.std(), a.min(), a.max(), a[-k:].mean(), a[-k:].mean() - a[:-k].mean()]


def featurize(df, top_codes):
    rows = []
    for _, r in df.iterrows():
        f = []
        for c in SENSORS:
            f += series_feats(parse(r[c])) if c in df.columns else [np.nan] * 6
        codes = str(r["input_ids"]).split() if isinstance(r["input_ids"], str) else []
        td = parse(str(r["input_time_diff"]).replace(" ", ",")) if isinstance(r["input_time_diff"], str) else np.array([np.nan])
        f += [len(codes), len(set(codes)), np.nanmin(td) if len(td) else np.nan, np.nanmedian(td) if len(td) else np.nan]
        f += [codes.count(c) for c in top_codes]
        rows.append(f)
    names = [f"{c}__{s}" for c in SENSORS for s in ("mean", "std", "min", "max", "last", "trend")]
    names += ["exc_count", "exc_unique", "exc_min_age", "exc_median_age"] + [f"code_{c}" for c in top_codes]
    return pd.DataFrame(rows, columns=names)


META = ["nc_ip_id", "sample_time", "down_start_time", "label_key"]


def feats_for_file(f, top, cache_dir, fresh):
    """One shard -> (meta + features) table, read in small batches (low memory) and cached on disk."""
    out = cache_dir / (Path(f).stem + ".parquet")
    if out.exists() and not fresh:
        return pd.read_parquet(out)
    pf = pq.ParquetFile(f)
    cols = [c for c in META + ["input_ids", "input_time_diff"] + SENSORS if c in pf.schema_arrow.names]
    parts, done, t0 = [], 0, time.time()
    for batch in pf.iter_batches(batch_size=500, columns=cols):
        d = batch.to_pandas()
        X = featurize(d, top).astype("float32")
        parts.append(pd.concat([d[META].reset_index(drop=True), X], axis=1))
        done += len(d)
        print(f"    {Path(f).name}: {done:,}/{pf.metadata.num_rows:,} rows  ({time.time() - t0:.0f}s)", end="\r", flush=True)
    print()
    res = pd.concat(parts, ignore_index=True)
    res.to_parquet(out)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default="LMID/open_train")
    ap.add_argument("--shards", nargs="*", type=int, default=None, help="only these shard numbers, e.g. --shards 1 2 3")
    ap.add_argument("--fresh", action="store_true", help="ignore cached features")
    ap.add_argument("--only", choices=["all", "exceptions", "sensors"], default="all",
                    help="use only the exception-log features, or only the sensor features")
    ap.add_argument("--drop", nargs="*", default=[], help="drop features whose name contains any of these words, "
                    "e.g. --drop hugepages cpu_power")
    a = ap.parse_args()
    p = a.path
    files = [p] if p.endswith(".parquet") else sorted(glob.glob(p + "/*.parquet"), key=lambda x: int(Path(x).stem) if Path(x).stem.isdigit() else 0)
    if a.shards:
        files = [f for f in files if Path(f).stem.isdigit() and int(Path(f).stem) in a.shards]
    if not files:
        sys.exit(f"no parquet files found in {p}")
    cache = Path("lmid_feats")
    cache.mkdir(exist_ok=True)
    tj = cache / "top_codes.json"
    if tj.exists() and not a.fresh:
        top = json.loads(tj.read_text())
    else:
        first = next(pq.ParquetFile(files[0]).iter_batches(batch_size=3000, columns=["input_ids"])).to_pandas()
        cnt = Counter(c for s_ in first["input_ids"].dropna() for c in str(s_).split())
        top = [c for c, _ in cnt.most_common(30)]
        tj.write_text(json.dumps(top))
    print(f"{len(files)} shard(s). Building features per shard (cached in .\\lmid_feats, so re-runs are fast)...")
    tabs = [feats_for_file(f, top, cache, a.fresh) for f in files]
    full = pd.concat(tabs, ignore_index=True)
    del tabs
    df = full[META].copy()
    X = full.drop(columns=META)
    del full
    df["label_key"] = pd.to_numeric(df["label_key"], errors="coerce").fillna(0).astype(int)
    st = pd.to_datetime(df["sample_time"], errors="coerce")
    ds = pd.to_datetime(df["down_start_time"].replace({"": np.nan, "None": np.nan}), errors="coerce")
    df["lead_h"] = ((ds - st).dt.total_seconds() / 3600).where(df.label_key == 1)
    print(f"{len(df):,} samples | {df.nc_ip_id.nunique():,} servers | "
          f"{int(df.label_key.sum())} positive samples on {df.loc[df.label_key == 1, 'nc_ip_id'].nunique()} failing servers")
    y, g = df.label_key.to_numpy(), df.nc_ip_id.to_numpy()
    exc = [c for c in X.columns if c.startswith(("exc_", "code_"))]
    if a.only == "exceptions":
        X = X[exc]
    elif a.only == "sensors":
        X = X.drop(columns=exc)
    if a.drop:
        X = X[[c for c in X.columns if not any(w in c for w in a.drop)]]
    print(f"features used: {X.shape[1]} (only={a.only}, dropped words={a.drop})")
    failing = set(df.loc[df.label_key == 1, "nc_ip_id"])
    neg = df.label_key == 0
    print(f"healthy-labelled samples that come from servers that ALSO have a failure label: "
          f"{int((neg & df.nc_ip_id.isin(failing)).sum())} of {int(neg.sum())}")

    n_fail = df.loc[df.label_key == 1, "nc_ip_id"].nunique()
    if n_fail < 15:
        print("\nToo few failing servers for a meaningful test - download more shards.")
        return
    k = 5 if n_fail >= 25 else 3
    oof = np.full(len(df), np.nan)
    for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=42).split(X, y, g):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.5, scale_pos_weight=5,
                               verbose=-1, random_state=42)
        m.fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
        print(f"  fold ROC-AUC {roc_auc_score(y[te], oof[te]):.3f}  PR-AUC {average_precision_score(y[te], oof[te]):.3f}"
              f"  (positives in fold: {int(y[te].sum())})")
    base = y.mean()
    roc, pr = roc_auc_score(y, oof), average_precision_score(y, oof)
    print(f"\nALL FOLDS: ROC-AUC {roc:.3f} | PR-AUC {pr:.3f} vs base rate {base:.4f} (ratio {pr / base:.1f}x)")

    print("\nBy how far ahead of the downtime the sample was taken (each group vs all healthy samples):")
    neg = y == 0
    for lo, hi in [(0, 6), (6, 24), (24, 48), (48, 73)]:
        pos = (y == 1) & (df.lead_h >= lo) & (df.lead_h < hi)
        if pos.sum() >= 5:
            idx = pos | neg
            print(f"  {lo:>2}-{hi:<2} h ahead: {int(pos.sum()):>4} samples  ROC-AUC {roc_auc_score(y[idx], oof[idx]):.3f}")

    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, colsample_bytree=0.5,
                           scale_pos_weight=5, verbose=-1, random_state=42).fit(X, y)
    imp = pd.Series(m.booster_.feature_importance("gain"), X.columns).sort_values(ascending=False).head(10)
    print("\nMost useful signals (all data, for explanation only):")
    print((imp / imp.sum()).round(3).to_string())
    print("\nVERDICT")
    if roc >= 0.75 and pr / base >= 3:
        print("  LEARNABLE: failing servers look different from healthy ones. Worth building the full pipeline.")
    elif roc >= 0.65:
        print("  WEAK: some signal. More shards would firm it up; treat as an early risk indicator only.")
    else:
        print("  NO USEFUL SIGNAL in these shards (near chance). Do not build on this.")
    if n_fail < 60:
        print(f"  (only {n_fail} failing servers: add shards to be sure)")


if __name__ == "__main__":
    main()
