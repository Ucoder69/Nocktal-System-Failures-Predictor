"""Inference: raw telemetry readings -> SYSTEM_OK / GPU_FAILURE + causes + current status."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import features as F
from .explain import explain

_ARRAY_FIELDS = {"gpu_core_temp": "core_temp", "gpu_mem_temp": "mem_temp",
                 "gpu_power": "gpu_power", "cpu_power": "cpu_power"}


def parse_times(readings: list[dict]) -> pd.DatetimeIndex:
    """Parse all timestamps in ONE call (per-reading parsing was ~80 % of the runtime)."""
    return pd.to_datetime([r["timestamp"] for r in readings], utc=True).tz_convert(None)


def readings_to_frame(hostname: str, readings: list[dict], ts: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    ts = parse_times(readings) if ts is None else ts
    rows = []
    for r, t in zip(readings, ts):
        row = {"timestamp": t, "hostname": hostname, "label": 0}
        xid = r.get("xid")
        xs = [x for x in (xid if isinstance(xid, (list, tuple)) else [xid]) if x is not None and x > 0]
        row["xid"] = float(max(xs)) if xs else np.nan
        for field, prefix in _ARRAY_FIELDS.items():
            for i, v in enumerate(r.get(field) or []):
                row[f"{prefix}_{i}"] = np.nan if v is None else float(v)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)


def _risk_level(score: float, thr: float) -> str:
    if score < 0.5 * thr:
        return "LOW"
    if score < thr:
        return "WATCH"
    return "CRITICAL" if score >= thr + 0.5 * (1 - thr) else "HIGH"


class FailurePredictor:
    def __init__(self, bundle: dict):
        self.b = bundle
        self.step = int(bundle["step_seconds"])
        self.names = bundle["feature_names"]
        self.horizons = sorted(bundle["horizons"])

    @classmethod
    def load(cls, path: str | Path = C.MODEL_PATH) -> "FailurePredictor":
        return cls(joblib.load(path))

    def info(self) -> dict:
        return {"version": self.b["version"], "trained_at": self.b["trained_at"],
                "horizons_minutes": self.horizons, "min_horizon_minutes": C.MIN_HORIZON_MIN,
                "expected_cadence_seconds": self.step, "failure_xids": self.b.get("failure_xids", "all"),
                "classes": {str(k): v for k, v in C.LABEL_NAMES.items()},
                "thresholds": {str(h): round(t, 4) for h, t in self.b["thresholds"].items()},
                "test_metrics": self.b.get("metrics", {}).get("horizons", {})}

    def pick_horizon(self, requested: int) -> int:
        if requested < C.MIN_HORIZON_MIN:
            raise ValueError(f"horizon_minutes must be >= {C.MIN_HORIZON_MIN}")
        for h in self.horizons:
            if h >= requested:
                return h
        raise ValueError(f"horizon_minutes {requested} exceeds the largest trained horizon "
                         f"({self.horizons[-1]})")

    def predict(self, hostname: str, readings: list[dict], horizon_minutes: int = C.MIN_HORIZON_MIN) -> dict:
        H = self.pick_horizon(horizon_minutes)
        ts = parse_times(readings)
        raw = readings_to_frame(hostname, readings, ts)
        df = F.add_signals(F.regularize(raw, self.step))
        x = F.last_row_features(df, self.step)        # newest row only (fast, same as training features)

        warnings = []
        span_min = (raw["timestamp"].max() - raw["timestamp"].min()).total_seconds() / 60
        if span_min < C.LONG_WINDOW_MIN:
            warnings.append(f"Only {span_min:.0f} min of history; send >= {C.LONG_WINDOW_MIN} min "
                            "for full accuracy (long-window features are missing).")
        if len(raw) > 1:
            med = raw["timestamp"].diff().dt.total_seconds().median()
            if med and med > 1.5 * self.step:   # faster data is simply averaged down
                warnings.append(f"Readings arrive every ~{med:.0f}s but the model expects "
                                f"{self.step}s data; gaps were forward-filled.")

        clf = self.b["models"][H]
        thr = float(self.b["thresholds"][H])
        score = float(clf.predict_proba(x)[0, 1])
        pred = int(score >= thr)

        causes = []
        if score >= 0.5 * thr:  # report causes for HIGH/CRITICAL and for WATCH
            contrib = clf.booster_.predict(x, pred_contrib=True)[0][:-1]
            causes = explain(contrib, x.to_numpy()[0], self.names)

        return {
            "hostname": hostname,
            "timestamp": raw["timestamp"].max().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "prediction": pred,
            "prediction_label": C.LABEL_NAMES[pred],
            "risk_score": round(score, 4),
            "risk_level": _risk_level(score, thr),
            "alert_threshold": round(thr, 4),
            "model_usable": bool(self.b.get("usable", {}).get(H, True)),
            "horizon_minutes": H,
            "requested_horizon_minutes": horizon_minutes,
            "expected_failure_causes": causes,
            "current_status": self._status(readings, ts, score, thr),
            "history": {"points_received": len(raw), "span_minutes": round(span_min, 1),
                        "warnings": warnings},
            "model": {"version": self.b["version"], "trained_at": self.b["trained_at"]},
        }

    # ---- current status (what is happening on the node right now) -------------
    def _status(self, readings, ts, score, thr) -> dict:
        last = readings[int(np.argmax(ts.values))]
        core = [np.nan if v is None else float(v) for v in (last.get("gpu_core_temp") or [])]
        mem = [np.nan if v is None else float(v) for v in (last.get("gpu_mem_temp") or [])]
        pw = [np.nan if v is None else float(v) for v in (last.get("gpu_power") or [])]
        alerts, gpus = [], []
        for i, c in enumerate(core):
            flags = []
            m = mem[i] if i < len(mem) else np.nan
            others = [x for j, x in enumerate(core) if j != i and not np.isnan(x)]
            if not np.isnan(c):
                if c >= C.CORE_TEMP_CRIT_C:
                    flags.append("CORE_TEMP_CRITICAL")
                elif c >= C.CORE_TEMP_WARN_C:
                    flags.append("CORE_TEMP_HIGH")
                if others and c - float(np.median(others)) >= C.GPU_IMBALANCE_C:
                    flags.append("HOTTER_THAN_OTHER_GPUS")
            if not np.isnan(m):
                if m >= C.MEM_TEMP_CRIT_C:
                    flags.append("MEM_TEMP_CRITICAL")
                elif m >= C.MEM_TEMP_WARN_C:
                    flags.append("MEM_TEMP_HIGH")
            gpus.append({"gpu_index": i,
                         "core_temp_c": None if np.isnan(c) else round(c, 1),
                         "mem_temp_c": None if np.isnan(m) else round(m, 1),
                         "power_w": None if i >= len(pw) or np.isnan(pw[i]) else round(pw[i], 1),
                         "flags": flags})
            alerts += [f"GPU {i}: {f}" for f in flags]

        # XIDs seen in the last 60 min of the supplied history
        cutoff = ts.max() - pd.Timedelta(minutes=60)
        xids = []
        for r, t in zip(readings, ts):
            if t < cutoff:
                continue
            v = r.get("xid")
            for x in (v if isinstance(v, (list, tuple)) else [v]):
                if x is not None and x > 0:     # -1 / 0 = "no error"
                    xids.append(int(x))
        observed = [{"xid": x, "description": C.XID_DESCRIPTIONS.get(x, "Unknown XID"),
                     "count_last_60min": xids.count(x)} for x in sorted(set(xids))]
        for o in observed:
            alerts.append(f"XID {o['xid']}: {o['description']}")

        hot = max((g for g in gpus if g["core_temp_c"] is not None),
                  key=lambda g: g["core_temp_c"], default=None)
        if alerts:
            overall = "DEGRADED"
        else:
            overall = "NORMAL"
        if score >= thr:
            overall = "FAILURE_PREDICTED"
        summary = (f"Hottest GPU: #{hot['gpu_index']} at {hot['core_temp_c']} C. " if hot else "") + \
                  (f"{len(alerts)} active alert(s)." if alerts else "No active alerts.")
        return {"overall": overall, "summary": summary, "alerts": alerts, "gpus": gpus,
                "cpu_power_w": [None if v is None else round(float(v), 1)
                                for v in (last.get("cpu_power") or [])],
                "observed_xid": observed}
