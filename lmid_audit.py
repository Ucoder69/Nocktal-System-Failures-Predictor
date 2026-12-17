"""Is the LMID result real, or an artefact?  Runs a fixed set of control experiments on the cached features.

Run from the folder that contains lmid_model_check.py and the lmid_feats cache (the same folder as before):

    python lmid_audit.py LMID/open_train --shards 1 2 3

It reuses the feature cache (.\\lmid_feats), so it only trains models (a few minutes). Nothing is downloaded.

Why: the first result (ROC-AUC 0.81) had top signals that can be hardware settings rather than failure warnings
(hugepages_free = a memory setting, cpu_power min = server model/idle state), and AUC was NOT highest closest
to the failure (0-6 h: 0.73, 24-48 h: 0.89), which a true precursor would not do. This script tests those doubts.
"""
import argparse
import glob
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import lmid_model_check as L

warnings.filterwarnings("ignore")
PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.5, scale_pos_weight=5, verbose=-1, random_state=42)


def load(path, shards):
    files = [path] if path.endswith(".parquet") else sorted(
        glob.glob(path + "/*.parquet"), key=lambda x: int(Path(x).stem) if Path(x).stem.isdigit() else 0)
    if shards:
        files = [f for f in files if Path(f).stem.isdigit() and int(Path(f).stem) in shards]
    if not files:
        sys.exit(f"no parquet files found in {path}")
    cache = Path("lmid_feats")
    cache.mkdir(exist_ok=True)
    tj = cache / "top_codes.json"
    if tj.exists():
        top = json.loads(tj.read_text())
    else:
        first = next(pq.ParquetFile(files[0]).iter_batches(batch_size=3000, columns=["input_ids"])).to_pandas()
        cnt = Counter(c for s_ in first["input_ids"].dropna() for c in str(s_).split())
        top = [c for c, _ in cnt.most_common(30)]
        tj.write_text(json.dumps(top))
    full = pd.concat([L.feats_for_file(f, top, cache, False) for f in files], ignore_index=True)
    df = full[L.META].copy()
    X = full.drop(columns=L.META)
    df["label_key"] = pd.to_numeric(df["label_key"], errors="coerce").fillna(0).astype(int)
    st = pd.to_datetime(df["sample_time"], errors="coerce")
    ds = pd.to_datetime(df["down_start_time"].replace({"": np.nan, "None": np.nan}), errors="coerce")
    df["lead_h"] = ((ds - st).dt.total_seconds() / 3600).where(df.label_key == 1)
    return df, X


def cv_oof(X, y, g, seed=42, k=5):
    oof = np.full(len(y), np.nan)
    for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X, y, g):
        m = lgb.LGBMClassifier(**{**PARAMS, "random_state": seed}).fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    return oof


def server_auc(oof, y, g):
    t = pd.DataFrame({"g": g, "s": oof, "y": y}).groupby("g").agg(s=("s", "mean"), y=("y", "max"))
    return roc_auc_score(t.y, t.s), int(t.y.sum()), len(t)


def boot_ci(oof, y, g, n=200, seed=0):
    """Resample SERVERS (not samples) so the CI reflects the real number of independent failures."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(g)
    idx = [np.where(codes == i)[0] for i in range(len(uniq))]
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        ii = np.concatenate([idx[p] for p in pick])
        if 0 < y[ii].sum() < len(ii):
            out.append(roc_auc_score(y[ii], oof[ii]))
    return np.percentile(out, [5, 95])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default="LMID/open_train")
    ap.add_argument("--shards", nargs="*", type=int, default=None)
    a = ap.parse_args()
    df, X = load(a.path, a.shards)
    y, g = df.label_key.to_numpy(), df.nc_ip_id.to_numpy()
    failing = set(df.loc[df.label_key == 1, "nc_ip_id"])
    neg = y == 0
    nf = len(failing)
    print(f"{len(df):,} samples | {df.nc_ip_id.nunique():,} servers | {int(y.sum())} positive samples on {nf} failing servers")

    # 1. data layout
    spf = df[df.nc_ip_id.isin(failing)].groupby("nc_ip_id").size()
    sph = df[~df.nc_ip_id.isin(failing)].groupby("nc_ip_id").size()
    n_neg_f = int((neg & df.nc_ip_id.isin(failing)).sum())
    print("\n1. LAYOUT")
    print(f"   samples per failing server: median {spf.median():.0f} | per healthy server: median {sph.median():.0f}")
    print(f"   healthy-labelled samples taken from failing servers (same server, earlier/later): {n_neg_f} of {int(neg.sum())}")
    if n_neg_f < 50:
        print("   -> almost no healthy samples from failing servers: the model can win by recognising WHICH servers fail "
              "(hardware model, rack, workload), not by seeing a warning. Check 4 and 5 matter a lot.")

    cols = list(X.columns)
    exc = [c for c in cols if c.startswith(("exc_", "code_"))]
    sens = [c for c in cols if c not in exc]
    dyn = [c for c in sens if c.endswith(("__std", "__trend"))]
    nohp = [c for c in cols if "hugepages" not in c]
    stat_like = [c for c in cols if any(w in c for w in ("hugepages", "cpu_power", "psu_power", "mem_power", "total_power",
                                                           "hardware_cpu1_temp", "hardware_cpu2_temp", "hardware_mem"))]
    configs = [
        ("all features (baseline)", cols),
        ("exception-log only", exc),
        ("sensors only", sens),
        ("no hugepages", nohp),
        ("no hugepages / power / hardware temps", [c for c in cols if c not in stat_like]),
        ("dynamic only (std + trend of sensors)", dyn),
    ]
    print("\n2. ABLATIONS (server-grouped 5-fold; sample-level ROC-AUC / PR-AUC, server-level ROC-AUC)")
    res = {}
    for name, fs in configs:
        if not fs:
            continue
        oof = cv_oof(X[fs], y, g)
        r, p = roc_auc_score(y, oof), average_precision_score(y, oof)
        sr, npos, ns = server_auc(oof, y, g)
        res[name] = (r, p, sr, oof)
        print(f"   {name:<42} ROC {r:.3f}  PR {p:.3f} ({p / y.mean():.1f}x)  server-level ROC {sr:.3f}  [{len(fs)} features]")

    base_oof = res["all features (baseline)"][3]
    lo, hi = boot_ci(base_oof, y, g)
    print(f"\n3. UNCERTAINTY: baseline ROC-AUC {res['all features (baseline)'][0]:.3f}; "
          f"90% interval when resampling servers: {lo:.3f} - {hi:.3f}  ({nf} failing servers)")

    print("\n4. SAME SERVER, BEFORE vs AFTER (only possible if healthy samples exist on failing servers)")
    m = df.nc_ip_id.isin(failing).to_numpy()
    if (m & neg).sum() >= 30 and (m & ~neg).sum() >= 30:
        print(f"   positives vs healthy samples of the SAME failing servers: ROC-AUC {roc_auc_score(y[m], base_oof[m]):.3f} "
              f"({int((m & neg).sum())} healthy / {int((m & ~neg).sum())} positive samples)")
        print("   This removes the 'which servers' confound. Near 0.5 = model only recognises server type.")
    else:
        print("   too few healthy samples on failing servers to test.")

    print("\n5. TIME TO FAILURE (baseline model)")
    for lo_, hi_ in [(0, 1), (1, 6), (6, 24), (24, 48), (48, 73)]:
        pos = (y == 1) & (df.lead_h >= lo_).to_numpy() & (df.lead_h < hi_).to_numpy()
        if pos.sum() >= 5:
            idx = pos | neg
            print(f"   {lo_:>2}-{hi_:<2} h ahead: {int(pos.sum()):>4} samples  ROC-AUC {roc_auc_score(y[idx], base_oof[idx]):.3f}")
    print("   A real precursor gets stronger as failure gets closer. A flat or humped curve = server identity/type signal.")

    print("\n6. STABILITY ACROSS SPLITS (3 different server splits)")
    rs = []
    for s in (1, 2, 3):
        rs.append(roc_auc_score(y, cv_oof(X, y, g, seed=s)))
    print(f"   ROC-AUC with different random server splits: {', '.join(f'{r:.3f}' for r in rs)}")

    b = res["all features (baseline)"][0]
    d = res.get("dynamic only (std + trend of sensors)", (0,))[0]
    n = res.get("no hugepages / power / hardware temps", (0,))[0]
    print("\nVERDICT")
    if b - n > 0.10:
        print(f"  CONFOUND LIKELY: removing hardware-setting-like features drops ROC {b:.3f} -> {n:.3f}. "
              "The score is mostly a server-type signal, not a warning.")
    elif d >= 0.70 and n >= 0.70:
        print(f"  HOLDS UP: still ROC {n:.3f} without static-looking features and {d:.3f} with only dynamic features.")
    else:
        print(f"  MIXED: no-static ROC {n:.3f}, dynamic-only ROC {d:.3f}. Treat as a weak early-risk indicator at best.")
    if nf < 100:
        print(f"  Only {nf} failing servers: the interval in section 3 is the honest range. Add shards 4-6 before building.")


if __name__ == "__main__":
    main()
