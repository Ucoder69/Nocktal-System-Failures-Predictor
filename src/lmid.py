"""Whole-server failure RISK model trained on Alibaba LMID (hours-to-days horizon).

One sample = one day of telemetry of one server (37 sensor series as text + exception-log sequence).
Label = the server goes down within ~72 h of the sample.  Honest scope: early risk score for WHOLE-SERVER failure,
validated with server-grouped cross-validation (a server is never in train and test at once).  Not GPU-specific,
and causes are signal GROUPS (cpu / memory / disk / power / temperature / exception log), not root causes.

Feature extraction is identical to lmid_model_check.py, so an existing ./lmid_feats cache is reused.
"""
from __future__ import annotations

import glob
import json
import os
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HORIZON_HOURS = 72
META = ["nc_ip_id", "sample_time", "down_start_time", "label_key"]
SENSORS = ["cpu_load1", "cpu_load5", "cpu_load15", "nic_down_cnt", "runq", "cpu_not_idle", "cpu_iowait", "cpu_system",
           "cpu_user", "cpu_steal", "cpu_nice", "mem_free", "mem_available_rate", "mem_swap_cached", "mem_swap_free",
           "mem_active", "mem_writeback", "mem_slab_size", "mem_sunreclaim", "mem_hardware_corrupted",
           "mem_hugepages_free", "mem_hugepages_rsvd", "disk_util", "disk_bps", "disk_iops", "disk_await", "disk_qu",
           "disk_rq", "disk_svctm", "hardware_cpu_power", "hardware_mem_power", "hardware_psu_power",
           "hardware_total_power", "hardware_cpu1_temp", "hardware_cpu2_temp", "hardware_mem1_temp",
           "hardware_mem2_temp"]
STATS = ("mean", "std", "min", "max", "last", "trend")
PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.5, scale_pos_weight=5, verbose=-1, random_state=42)

# ---- feature name -> cause group -------------------------------------------------------------------------------
CAUSES = {
    "EXCEPTION_LOG_PATTERN": "Unusual hardware/system exception-log codes (more distinct codes, or specific codes) before the sample",
    "CPU_LOAD_ANOMALY": "CPU load / scheduler pressure differs from healthy servers",
    "MEMORY_ANOMALY": "Memory behaviour (free / active / slab / hugepages / corrected errors) differs from healthy servers",
    "DISK_ANOMALY": "Disk utilisation / latency / throughput differs from healthy servers",
    "POWER_ANOMALY": "Server, CPU or memory power draw differs from healthy servers",
    "TEMPERATURE_ANOMALY": "CPU or memory temperature differs from healthy servers",
    "NETWORK_ANOMALY": "Network interface down events",
}


def group_of(feature: str) -> str:
    if feature.startswith(("exc_", "code_")):
        return "EXCEPTION_LOG_PATTERN"
    if feature.startswith("nic_"):
        return "NETWORK_ANOMALY"
    if feature.startswith(("mem_",)):
        return "MEMORY_ANOMALY"
    if feature.startswith("disk_"):
        return "DISK_ANOMALY"
    if feature.startswith("hardware_") and "temp" in feature:
        return "TEMPERATURE_ANOMALY"
    if feature.startswith("hardware_"):
        return "POWER_ANOMALY"
    return "CPU_LOAD_ANOMALY"


# ---- parsing / features ----------------------------------------------------------------------------------------
def parse(s):
    """Comma-separated text (or a list) -> float array."""
    if isinstance(s, (list, tuple, np.ndarray)):
        return np.asarray(s, dtype=float) if len(s) else np.array([np.nan])
    if not isinstance(s, str) or not s:
        return np.array([np.nan])
    try:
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


def feature_names(top_codes) -> list[str]:
    return ([f"{c}__{s}" for c in SENSORS for s in STATS] + ["exc_count", "exc_unique", "exc_min_age", "exc_median_age"]
            + [f"code_{c}" for c in top_codes])


def featurize(df: pd.DataFrame, top_codes) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        f = []
        for c in SENSORS:
            f += series_feats(parse(r[c])) if c in df.columns else [np.nan] * 6
        ids = r.get("input_ids")
        if isinstance(ids, (list, tuple)):
            ids = " ".join(map(str, ids))
        codes = str(ids).split() if isinstance(ids, str) else []
        tdv = r.get("input_time_diff")
        if isinstance(tdv, (list, tuple, np.ndarray)):
            td = np.asarray(tdv, dtype=float) if len(tdv) else np.array([np.nan])
        elif isinstance(tdv, str):
            td = parse(tdv.replace(" ", ","))
        else:
            td = np.array([np.nan])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f += [len(codes), len(set(codes)), np.nanmin(td) if len(td) else np.nan, np.nanmedian(td) if len(td) else np.nan]
        f += [codes.count(c) for c in top_codes]
        rows.append(f)
    return pd.DataFrame(rows, columns=feature_names(top_codes)).astype("float32")


def shard_files(path: str, shards=None) -> list[str]:
    files = [path] if path.endswith(".parquet") else sorted(
        glob.glob(path + "/*.parquet"), key=lambda x: int(Path(x).stem) if Path(x).stem.isdigit() else 0)
    if shards:
        files = [f for f in files if Path(f).stem.isdigit() and int(Path(f).stem) in shards]
    return files


def get_top_codes(files, cache_dir: Path) -> list[str]:
    import pyarrow.parquet as pq
    tj = cache_dir / "top_codes.json"
    if tj.exists():
        return json.loads(tj.read_text())
    first = next(pq.ParquetFile(files[0]).iter_batches(batch_size=3000, columns=["input_ids"])).to_pandas()
    cnt = Counter(c for s_ in first["input_ids"].dropna() for c in str(s_).split())
    top = [c for c, _ in cnt.most_common(30)]
    cache_dir.mkdir(exist_ok=True)
    tj.write_text(json.dumps(top))
    return top


def shard_features(f: str, top, cache_dir: Path, only_rows: set | None = None, quiet=False) -> pd.DataFrame:
    """One shard -> META + features. Cached on disk (same format as lmid_model_check.py) when only_rows is None."""
    import pyarrow.parquet as pq
    out = cache_dir / (Path(f).stem + ".parquet")
    if only_rows is None and out.exists():
        return pd.read_parquet(out)
    pf = pq.ParquetFile(f)
    cols = [c for c in META + ["input_ids", "input_time_diff"] + SENSORS if c in pf.schema_arrow.names]
    parts, seen, done, t0 = [], 0, 0, time.time()
    for batch in pf.iter_batches(batch_size=500, columns=cols):
        d = batch.to_pandas()
        if only_rows is not None:
            keep = [i for i in range(len(d)) if seen + i in only_rows]
            seen += len(d)
            if not keep:
                continue
            d = d.iloc[keep]
        X = featurize(d, top)
        parts.append(pd.concat([d[[c for c in META if c in d.columns]].reset_index(drop=True), X], axis=1))
        done += len(d)
        if not quiet:
            print(f"    {Path(f).name}: {done:,} rows  ({time.time() - t0:.0f}s)", end="\r", flush=True)
    if not quiet:
        print()
    res = pd.concat(parts, ignore_index=True)
    if only_rows is None:
        cache_dir.mkdir(exist_ok=True)
        res.to_parquet(out)
    return res


def _lead_hours(df):
    st = pd.to_datetime(df["sample_time"], errors="coerce")
    ds = pd.to_datetime(df["down_start_time"].replace({"": np.nan, "None": np.nan}), errors="coerce")
    return ((ds - st).dt.total_seconds() / 3600).where(df.label_key == 1)


# ---- training --------------------------------------------------------------------------------------------------
def _server_auc(oof, y, g):
    from sklearn.metrics import roc_auc_score
    t = pd.DataFrame({"g": g, "s": oof, "y": y}).groupby("g").agg(s=("s", "mean"), y=("y", "max"))
    return float(roc_auc_score(t.y, t.s))


def _boot_ci(oof, y, g, n=200, seed=0):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(g)
    idx = [np.where(codes == i)[0] for i in range(len(uniq))]
    out = []
    for _ in range(n):
        ii = np.concatenate([idx[p] for p in rng.integers(0, len(uniq), len(uniq))])
        if 0 < y[ii].sum() < len(ii):
            out.append(roc_auc_score(y[ii], oof[ii]))
    return [float(v) for v in np.percentile(out, [5, 95])]


def pick_thresholds(y, oof) -> dict:
    """watch = flags <=5 % of samples (and no looser than 70 % recall), alert = best F1, shutdown = first level with >=50 % precision (and >=20 positives above)."""
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(y, oof)
    p, r = p[:-1], r[:-1]
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    alert = float(t[int(np.argmax(f1))])
    # watch = the stricter of "70 % recall" and "flag at most ~5 % of samples" (70 % recall alone flagged 19 % of
    # servers at 4 % precision on LMID - too noisy to show a GUI user)
    ok = np.where(r >= 0.70)[0]
    watch = float(t[ok[-1]]) if len(ok) else alert
    watch = max(watch, float(np.quantile(oof, 0.95)))
    watch = min(watch, alert)
    shutdown = None
    for i in range(len(t)):
        if p[i] >= 0.5 and (oof >= t[i]).sum() and ((oof >= t[i]) & (y == 1)).sum() >= 20:
            shutdown = float(t[i])
            break
    if shutdown is not None and shutdown < alert:
        shutdown = alert
    at = lambda th: dict(precision=float(((oof >= th) & (y == 1)).sum() / max((oof >= th).sum(), 1)),
                         recall=float(((oof >= th) & (y == 1)).sum() / max(y.sum(), 1)),
                         flagged_fraction=float((oof >= th).mean()))
    return dict(watch=watch, alert=alert, shutdown=shutdown,
                at_watch=at(watch), at_alert=at(alert), at_shutdown=at(shutdown) if shutdown is not None else None)


def train(data: str, shards=None, cache="lmid_feats", out_dir="outputs") -> dict:
    import joblib
    import lightgbm as lgb
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    files = shard_files(data, shards)
    if not files:
        raise SystemExit(f"no parquet files found in {data}")
    cache_dir, out = Path(cache), Path(out_dir)
    out.mkdir(exist_ok=True, parents=True)
    top = get_top_codes(files, cache_dir)
    print(f"{len(files)} shard(s); features are cached in {cache_dir}\\ (re-runs are fast)")
    full = pd.concat([shard_features(f, top, cache_dir) for f in files], ignore_index=True)
    df, X = full[META].copy(), full.drop(columns=META)
    df["label_key"] = pd.to_numeric(df["label_key"], errors="coerce").fillna(0).astype(int)
    y, g = df.label_key.to_numpy(), df.nc_ip_id.to_numpy()
    n_fail = df.loc[df.label_key == 1, "nc_ip_id"].nunique()
    print(f"{len(df):,} samples | {df.nc_ip_id.nunique():,} servers | {int(y.sum())} positive samples on {n_fail} failing servers")
    if n_fail < 15:
        raise SystemExit("too few failing servers to train/validate - use more shards")

    oof = np.full(len(df), np.nan)
    folds = []
    for tr, te in StratifiedGroupKFold(5 if n_fail >= 25 else 3, shuffle=True, random_state=42).split(X, y, g):
        m = lgb.LGBMClassifier(**PARAMS).fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
        folds.append(float(roc_auc_score(y[te], oof[te])))
        print(f"  fold ROC-AUC {folds[-1]:.3f}")
    base = float(y.mean())
    roc, pr = float(roc_auc_score(y, oof)), float(average_precision_score(y, oof))
    th = pick_thresholds(y, oof)
    usable = bool(pr >= 2 * base and roc >= 0.65)
    lead = _lead_hours(df)
    by_lead = {}
    for lo, hi in [(0, 6), (6, 24), (24, 48), (48, 73)]:
        pos = (y == 1) & (lead >= lo).to_numpy() & (lead < hi).to_numpy()
        if pos.sum() >= 5:
            idx = pos | (y == 0)
            by_lead[f"{lo}-{hi}h"] = dict(n=int(pos.sum()), roc_auc=float(roc_auc_score(y[idx], oof[idx])))
    metrics = dict(n_samples=int(len(df)), n_servers=int(df.nc_ip_id.nunique()), n_failing_servers=int(n_fail),
                   n_positive_samples=int(y.sum()), base_rate=base, roc_auc=roc, pr_auc=pr, pr_ratio=pr / base,
                   server_level_roc_auc=_server_auc(oof, y, g), roc_auc_ci90_resampling_servers=_boot_ci(oof, y, g),
                   fold_roc_auc=folds, by_hours_before_failure=by_lead, thresholds=th, usable=usable,
                   validation="StratifiedGroupKFold by server (out-of-fold); times are anonymised so no date split")
    final = lgb.LGBMClassifier(**PARAMS).fit(X, y)
    neg_scores = np.sort(oof[y == 0])
    q = np.quantile(neg_scores, np.linspace(0, 1, 1001)).tolist()
    imp = pd.Series(final.booster_.feature_importance("gain"), X.columns).sort_values(ascending=False)
    bundle = dict(model=final, feature_names=list(X.columns), top_codes=top, thresholds=th, usable=usable,
                  healthy_score_quantiles=q, horizon_hours=HORIZON_HOURS, metrics=metrics,
                  version=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
                  trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), data_source="Alibaba LMID (HF AliyunECSAlgos/LMID)")
    joblib.dump(bundle, out / "lmid_bundle.joblib")
    (out / "lmid_metrics.json").write_text(json.dumps(metrics, indent=1))
    (imp / imp.sum()).head(40).to_csv(out / "lmid_feature_importance.csv", header=["gain_share"])
    print(f"\nOUT-OF-FOLD: ROC-AUC {roc:.3f} (90% interval {metrics['roc_auc_ci90_resampling_servers'][0]:.3f}-"
          f"{metrics['roc_auc_ci90_resampling_servers'][1]:.3f}) | server-level {metrics['server_level_roc_auc']:.3f} | "
          f"PR-AUC {pr:.3f} vs base {base:.4f} ({pr / base:.1f}x) | usable={usable}")
    sd = "none (precision never reaches 50%)" if th["shutdown"] is None else f"{th['shutdown']:.3f}"
    print(f"thresholds: watch {th['watch']:.3f} | alert {th['alert']:.3f} | shutdown {sd}")
    print(f"saved {out / 'lmid_bundle.joblib'}, lmid_metrics.json, lmid_feature_importance.csv")
    return metrics


# ---- scoring ---------------------------------------------------------------------------------------------------
class RiskPredictor:
    def __init__(self, bundle: dict):
        self.b = bundle
        self.model = bundle["model"]
        self.names = bundle["feature_names"]
        self.top = bundle["top_codes"]
        self.th = bundle["thresholds"]
        self.q = np.asarray(bundle["healthy_score_quantiles"])

    @classmethod
    def load(cls, path="outputs/lmid_bundle.joblib"):
        import joblib
        if not Path(path).exists():
            raise SystemExit(f"{path} not found - train first: python -m src.lmid_cli train --data LMID/open_train")
        return cls(joblib.load(path))

    # records: list of dicts {"hostname","timestamp","sensors":{name: list|"a,b,c"},"input_ids":"17-46 ...","input_time_diff":"50 55 ..."}
    @staticmethod
    def records_to_frame(records: list[dict]) -> pd.DataFrame:
        rows = []
        for r in records:
            row = dict(nc_ip_id=r.get("hostname"), sample_time=r.get("timestamp"))
            row.update(r.get("sensors", {}))
            row["input_ids"] = r.get("input_ids")
            row["input_time_diff"] = r.get("input_time_diff")
            rows.append(row)
        return pd.DataFrame(rows)

    def score_frame(self, raw: pd.DataFrame, explain=True):
        X = featurize(raw, self.top)[self.names]
        p = self.model.predict_proba(X)[:, 1]
        contrib = self.model.booster_.predict(X, pred_contrib=True) if explain else None
        return X, p, contrib

    def level(self, s: float) -> tuple[str, str]:
        th = self.th
        if not self.b["usable"]:
            return "UNKNOWN", "UNKNOWN"
        if th["shutdown"] is not None and s >= th["shutdown"]:
            return "SHUTDOWN", "CRITICAL"
        if s >= th["alert"]:
            return "WARNING", "HIGH"
        if s >= th["watch"]:
            return "WARNING", "MEDIUM"
        return "HEALTHY", "LOW"

    def causes(self, x_row: pd.Series, contrib_row: np.ndarray, k_ev=3) -> list[dict]:
        c = pd.Series(contrib_row[:-1], index=self.names)
        pos = c.clip(lower=0)
        if pos.sum() <= 0:
            return []
        by_g = pos.groupby([group_of(n) for n in pos.index]).sum().sort_values(ascending=False)
        out = []
        for gname, v in by_g.head(3).items():
            if v / pos.sum() < 0.05:
                continue
            feats = pos[[n for n in pos.index if group_of(n) == gname]].sort_values(ascending=False).head(k_ev)
            out.append(dict(cause=gname, description=CAUSES[gname], confidence=round(float(v / pos.sum()), 3),
                            evidence=[dict(feature=n, value=None if not np.isfinite(x_row[n]) else round(float(x_row[n]), 3),
                                           impact=round(float(i), 3)) for n, i in feats.items() if i > 0]))
        return out

    def percentile(self, s: float) -> float:
        return round(float(np.searchsorted(self.q, s) / len(self.q) * 100), 1)

    @staticmethod
    def current_status(raw_row: pd.Series, x_row: pd.Series) -> dict:
        def g(name, stat):
            v = x_row.get(f"{name}__{stat}")
            return None if v is None or not np.isfinite(v) else round(float(v), 2)
        alerts = []
        for t in ("hardware_cpu1_temp", "hardware_cpu2_temp", "hardware_mem1_temp", "hardware_mem2_temp"):
            m = g(t, "max")
            if m is not None and m >= 85:
                alerts.append(f"{t.replace('hardware_', '').replace('_', ' ')} reached {m} C in the last day")
        if (g("mem_hardware_corrupted", "max") or 0) > 0:
            alerts.append("memory reports hardware-corrupted pages")
        if (g("nic_down_cnt", "max") or 0) > 0:
            alerts.append("network interface down events")
        return dict(
            window="last ~24 h of telemetry",
            cpu_load1_mean=g("cpu_load1", "mean"), disk_util_mean=g("disk_util", "mean"),
            total_power_w_mean=g("hardware_total_power", "mean"), cpu1_temp_c_max=g("hardware_cpu1_temp", "max"),
            mem1_temp_c_max=g("hardware_mem1_temp", "max"), exception_codes=int(x_row.get("exc_count", 0) or 0),
            distinct_exception_codes=int(x_row.get("exc_unique", 0) or 0), alerts=alerts)

    def host_entry(self, host, ts, s, x_row, contrib_row, raw_row, detail=True) -> dict:
        status, level = self.level(s)
        usable = self.b["usable"]
        pred = int(usable and s >= self.th["alert"])
        causes = self.causes(x_row, contrib_row) if status in ("WARNING", "SHUTDOWN") else []
        reasons = []
        if not usable:
            reasons.append("Model has no skill on validation - risk not shown")
        elif status != "HEALTHY":
            reasons.append(f"Risk score {s:.3f} is above the {'alert' if level in ('HIGH', 'CRITICAL') else 'watch'} threshold "
                           f"(higher than {self.percentile(s)}% of healthy servers)")
        action = {"HEALTHY": "No action.",
                  "WARNING": f"Schedule inspection / migrate critical jobs (elevated whole-server failure risk within ~{HORIZON_HOURS} h).",
                  "SHUTDOWN": f"Drain running jobs and take the server out of service (very high risk within ~{HORIZON_HOURS} h).",
                  "UNKNOWN": "Model not usable."}[status]
        e = dict(hostname=host, status=status, reasons=reasons, prediction=pred,
                 prediction_label="SYSTEM_FAILURE_RISK" if pred else "SYSTEM_OK", risk_score=round(float(s), 4),
                 risk_percentile=self.percentile(s), risk_level=level, horizon_hours=HORIZON_HOURS,
                 top_cause=causes[0]["cause"] if causes else None, data_timestamp=str(ts), recommended_action=action)
        if detail and status in ("WARNING", "SHUTDOWN"):
            e["detail"] = dict(expected_failure_causes=causes, current_status=self.current_status(raw_row, x_row),
                               alert_threshold=round(self.th["alert"], 4), watch_threshold=round(self.th["watch"], 4),
                               shutdown_threshold=None if self.th["shutdown"] is None else round(self.th["shutdown"], 4),
                               horizon_hours=HORIZON_HOURS, model=dict(version=self.b["version"], trained_at=self.b["trained_at"]))
        return e

    def wrap(self, entries: list[dict]) -> dict:
        order = {"SHUTDOWN": 0, "WARNING": 1, "UNKNOWN": 2, "HEALTHY": 3}
        entries.sort(key=lambda e: (order[e["status"]], -e["risk_score"]))
        counts = Counter(e["status"] for e in entries)
        m = self.b["metrics"]
        return dict(
            generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            report_type="server_risk_daily",
            model=dict(version=self.b["version"], horizon_hours=HORIZON_HOURS, horizon_minutes=HORIZON_HOURS * 60,
                       classes={"0": "SYSTEM_OK", "1": "SYSTEM_FAILURE_RISK"}, usable=self.b["usable"],
                       validation=dict(roc_auc=round(m["roc_auc"], 3), server_level_roc_auc=round(m["server_level_roc_auc"], 3),
                                       pr_auc_vs_base=round(m["pr_ratio"], 1), failing_servers=m["n_failing_servers"],
                                       method=m["validation"]),
                       scope="Whole-server failure risk within ~72 h from one day of telemetry; causes are signal groups, not root causes.",
                       data_source=self.b["data_source"]),
            total_hosts=len(entries),
            counts={k: counts.get(k, 0) for k in ("HEALTHY", "WARNING", "SHUTDOWN", "UNKNOWN")},
            hosts=entries)

    def report(self, raw: pd.DataFrame, hosts, stamps) -> dict:
        X, p, contrib = self.score_frame(raw)
        return self.wrap([self.host_entry(hosts[i], stamps[i], p[i], X.iloc[i], contrib[i], raw.iloc[i]) for i in range(len(raw))])


def write_json_atomic(obj: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)
    return path


def latest_rows(file: str) -> set:
    """Global row numbers of the latest sample per server in one shard (reads only 2 small columns)."""
    import pyarrow.parquet as pq
    t = pq.read_table(file, columns=["nc_ip_id", "sample_time"]).to_pandas()
    t["row"] = np.arange(len(t))
    t["st"] = pd.to_datetime(t["sample_time"], errors="coerce")
    return set(t.sort_values("st").groupby("nc_ip_id").tail(1)["row"].tolist())


def score_parquet(file: str, bundle="outputs/lmid_bundle.joblib", out="outputs/server_risk_report.json",
                  max_servers: int | None = None) -> dict:
    """Daily batch scoring: the most recent sample of every server in a shard -> JSON report for the GUI."""
    pred = RiskPredictor.load(bundle)
    rows = latest_rows(file)
    if max_servers and len(rows) > max_servers:
        rows = set(sorted(rows)[:max_servers])
    f = shard_features(file, pred.top, Path("lmid_feats"), only_rows=rows)
    # raw rows are not needed beyond the feature table (current_status is built from features)
    X = f.drop(columns=[c for c in META if c in f.columns])[pred.names]
    p = pred.model.predict_proba(X)[:, 1]
    contrib = pred.model.booster_.predict(X, pred_contrib=True)
    hosts = f["nc_ip_id"].tolist()
    stamps = f["sample_time"].astype(str).tolist()
    entries = [pred.host_entry(hosts[i], stamps[i], p[i], X.iloc[i], contrib[i], None) for i in range(len(X))]
    rep = pred.wrap(entries)
    write_json_atomic(rep, out)
    return rep
