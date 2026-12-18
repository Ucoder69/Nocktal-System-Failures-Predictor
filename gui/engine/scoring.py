"""Self-contained LMID whole-server risk scoring (feature extraction identical to the training code)."""
from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HORIZON_HOURS = 72
GUI_ROOT = Path(__file__).resolve().parent.parent
MIN_SENSOR_CHANNELS = 10
SENSORS = ["cpu_load1", "cpu_load5", "cpu_load15", "nic_down_cnt", "runq", "cpu_not_idle", "cpu_iowait", "cpu_system",
           "cpu_user", "cpu_steal", "cpu_nice", "mem_free", "mem_available_rate", "mem_swap_cached", "mem_swap_free",
           "mem_active", "mem_writeback", "mem_slab_size", "mem_sunreclaim", "mem_hardware_corrupted",
           "mem_hugepages_free", "mem_hugepages_rsvd", "disk_util", "disk_bps", "disk_iops", "disk_await", "disk_qu",
           "disk_rq", "disk_svctm", "hardware_cpu_power", "hardware_mem_power", "hardware_psu_power",
           "hardware_total_power", "hardware_cpu1_temp", "hardware_cpu2_temp", "hardware_mem1_temp",
           "hardware_mem2_temp"]
STATS = ("mean", "std", "min", "max", "last", "trend")

CAUSES = {
    "EXCEPTION_LOG_PATTERN": "Unusual hardware/system exception-log codes",
    "CPU_LOAD_ANOMALY": "CPU load / scheduler pressure differs from healthy servers",
    "MEMORY_ANOMALY": "Memory behaviour differs from healthy servers",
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
    if feature.startswith("mem_"):
        return "MEMORY_ANOMALY"
    if feature.startswith("disk_"):
        return "DISK_ANOMALY"
    if feature.startswith("hardware_") and "temp" in feature:
        return "TEMPERATURE_ANOMALY"
    if feature.startswith("hardware_"):
        return "POWER_ANOMALY"
    return "CPU_LOAD_ANOMALY"


def parse(s):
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


def feature_names(top_codes):
    return ([f"{c}__{s}" for c in SENSORS for s in STATS] + ["exc_count", "exc_unique", "exc_min_age", "exc_median_age"]
            + [f"code_{c}" for c in top_codes])


def featurize_record(rec: dict, top_codes) -> list[float]:
    sensors = rec.get("sensors", {})
    f = []
    for c in SENSORS:
        f += series_feats(parse(sensors[c])) if c in sensors else [np.nan] * 6
    ids = rec.get("input_ids")
    if rec.get("input_counts"):
        ids = " ".join(f"{k} " * int(v) for k, v in rec["input_counts"].items()).strip()
    if isinstance(ids, (list, tuple)):
        ids = " ".join(map(str, ids))
    codes = str(ids).split() if isinstance(ids, str) else []
    tdv = rec.get("input_time_diff")
    if isinstance(tdv, (list, tuple, np.ndarray)):
        td = np.asarray(tdv, dtype=float) if len(tdv) else np.array([np.nan])
    elif isinstance(tdv, str) and tdv.strip():
        td = parse(tdv.replace(" ", ","))
    else:
        td = np.array([np.nan])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f += [len(codes), len(set(codes)), np.nanmin(td) if len(td) else np.nan,
              np.nanmedian(td) if len(td) else np.nan]
    f += [codes.count(c) for c in top_codes]
    return f


def resolve_model_dir(model_dir: str | Path | None = None) -> Path:
    """Model folder, in order: argument, $LMID_MODEL_DIR, <root>/outputs (written by `python -m src.lmid_cli train`)."""
    candidates = [Path(model_dir)] if model_dir else []
    if os.getenv("LMID_MODEL_DIR"):
        candidates.append(Path(os.environ["LMID_MODEL_DIR"]))
    candidates.append(GUI_ROOT.parent / "outputs")
    for d in candidates:
        if (d / "lmid_bundle.joblib").exists():
            return d
    raise FileNotFoundError(
        "lmid_bundle.joblib not found. Train it from the project root: "
        "python -m src.lmid_cli train --data LMID/open_train   (or set LMID_MODEL_DIR). Looked in: "
        + ", ".join(str(c) for c in candidates))


class Engine:
    def __init__(self, model_dir: str | Path | None = None):
        import joblib
        d = resolve_model_dir(model_dir)
        self.dir = d
        self.b = joblib.load(d / "lmid_bundle.joblib")
        self.model = self.b["model"]
        self.names = self.b["feature_names"]
        self.top = self.b["top_codes"]
        self.th = self.b["thresholds"]
        self.q = np.asarray(self.b["healthy_score_quantiles"])
        self.metrics = json.loads((d / "lmid_metrics.json").read_text()) if (d / "lmid_metrics.json").exists() else self.b["metrics"]
        hp = d / "lmid_holdout_by_server.json"
        self.holdout = json.loads(hp.read_text()) if hp.exists() else None
        self._cols = feature_names(self.top)

    def _levels(self, src: dict, with_flags: bool) -> dict:
        out = {}
        for name in ("watch", "alert", "shutdown"):
            if name == "shutdown" and self.th.get("shutdown") is None:
                out[name] = None
                continue
            v = src.get(name) if not with_flags else src.get(f"at_{name}")
            out[name] = None if not v else dict(
                precision=round(float(v["precision"]), 3), recall=round(float(v["recall"]), 3),
                flagged=round(float(v.get("flagged_fraction", 0.0)), 4))
        return out

    def info(self) -> dict:
        m = self.metrics
        th = self.th
        out = dict(version=self.b["version"], horizon_hours=HORIZON_HOURS, roc_auc=round(m["roc_auc"], 3),
                   roc_ci=[round(v, 3) for v in m.get("roc_auc_ci90_resampling_servers", [])] or None,
                   server_roc_auc=round(m["server_level_roc_auc"], 3), pr_ratio=round(m["pr_ratio"], 1),
                   failing_servers=m.get("n_failing_servers"), samples=m.get("n_samples"),
                   thresholds=dict(watch=th["watch"], alert=th["alert"], shutdown=th.get("shutdown")),
                   levels=self._levels(th, True), usable=bool(self.b.get("usable", True)))
        if self.holdout:
            h = self.holdout
            out["holdout"] = dict(roc_auc=round(h["roc_auc"], 3), ci=[round(v, 3) for v in h["roc_auc_ci90_resampling_servers"]],
                                  failing_servers=h["n_failing_servers"], pr_ratio=round(h["pr_ratio"], 1),
                                  levels={k: (None if not v else dict(precision=round(v["precision"], 3), recall=round(v["recall"], 3),
                                                                      flagged=round(v["flagged_fraction"], 4)))
                                          for k, v in h["levels"].items()})
        return out

    def status(self, s: float) -> tuple[str, str]:
        th = self.th
        if th.get("shutdown") is not None and s >= th["shutdown"]:
            return "SHUTDOWN", "CRITICAL"
        if s >= th["alert"]:
            return "WARNING", "HIGH"
        if s >= th["watch"]:
            return "WARNING", "MEDIUM"
        return "HEALTHY", "LOW"

    def score(self, rec: dict) -> dict:
        row = featurize_record(rec, self.top)
        X = pd.DataFrame([row], columns=self._cols).astype("float32")[self.names]
        p = float(self.model.predict_proba(X)[:, 1][0])
        contrib = self.model.booster_.predict(X, pred_contrib=True)[0]
        status, level = self.status(p)
        x = X.iloc[0]
        coverage = sum(1 for c in SENSORS if np.isfinite(x.get(f"{c}__mean", np.nan)))
        return dict(score=p, coverage=coverage, status=status, level=level,
                    percentile=round(float(np.searchsorted(self.q, p) / len(self.q) * 100), 1),
                    causes=self._causes(x, contrib) if p >= self.th["watch"] else [],
                    snapshot=self._snapshot(x))

    def _causes(self, x_row, contrib_row, k_ev=3):
        c = pd.Series(contrib_row[:-1], index=self.names)
        pos = c.clip(lower=0)
        if pos.sum() <= 0:
            return []
        by_g = pos.groupby([group_of(n) for n in pos.index]).sum().sort_values(ascending=False)
        out = []
        for g, v in by_g.head(4).items():
            if v / pos.sum() < 0.05:
                continue
            feats = pos[[n for n in pos.index if group_of(n) == g]].sort_values(ascending=False).head(k_ev)
            out.append(dict(cause=g, description=CAUSES[g], share=round(float(v / pos.sum()), 3),
                            evidence=[dict(feature=n, value=None if not np.isfinite(x_row[n]) else round(float(x_row[n]), 3),
                                           impact=round(float(i), 3)) for n, i in feats.items() if i > 0]))
        return out

    @staticmethod
    def _snapshot(x):
        def g(n, s):
            v = x.get(f"{n}__{s}")
            return None if v is None or not np.isfinite(v) else round(float(v), 3)
        return dict(cpu1_temp=g("hardware_cpu1_temp", "last"), cpu2_temp=g("hardware_cpu2_temp", "last"),
                    mem1_temp=g("hardware_mem1_temp", "last"), mem2_temp=g("hardware_mem2_temp", "last"),
                    power=g("hardware_total_power", "mean"), load=g("cpu_load1", "mean"),
                    disk_util=g("disk_util", "mean"), mem_free=g("mem_free", "last"),
                    exc_count=int(x.get("exc_count", 0) or 0), exc_unique=int(x.get("exc_unique", 0) or 0))


def projected_hours(history: list[tuple[float, float]], target_thr: float | None, alert_thr: float) -> float | None:
    """history: [(t_hours, score)] oldest->newest. Linear extrapolation in logit space to `target_thr` (the critical
    threshold, or the alert threshold when the model has no critical level). None when risk is not rising or there is no target.
    Estimate only; not validated by the model metrics."""
    if target_thr is None:
        return None
    pts = history[-6:]
    if len(pts) < 3 or pts[-1][1] < alert_thr * 0.5:
        return None
    lg = lambda p: math.log(max(min(p, 0.999), 1e-4) / (1 - max(min(p, 0.999), 1e-4)))
    t = np.array([p[0] for p in pts]); y = np.array([lg(p[1]) for p in pts])
    if t[-1] - t[0] <= 0:
        return None
    slope, icpt = np.polyfit(t - t[-1], y, 1)
    if slope <= 1e-3:
        return None
    target = lg(target_thr)
    cur = slope * 0 + icpt
    if cur >= target:
        return 0.0
    h = (target - cur) / slope
    return round(float(h), 1) if h <= HORIZON_HOURS else None
