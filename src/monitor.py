"""Fleet monitor (no network, no API): feed it readings, get a JSON-serialisable report.

Used by the GUI in-process:

    from src.predictor import FailurePredictor
    from src.monitor import FleetMonitor
    mon = FleetMonitor(FailurePredictor.load())
    mon.ingest("node0001", readings)          # call every minute with the new reading(s)
    report = mon.fleet()                      # dict -> json.dumps(report)
    mon.write_report("outputs/fleet_report.json")   # or let the GUI read this file

Dashboard status per node: HEALTHY / WARNING / SHUTDOWN (UNKNOWN = no data / too little history).
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

from . import config as C
from .predictor import FailurePredictor

HEALTHY, WARNING, SHUTDOWN, UNKNOWN = "HEALTHY", "WARNING", "SHUTDOWN", "UNKNOWN"
ACTIONS = {
    HEALTHY: "No action needed.",
    WARNING: "Monitor closely; avoid scheduling new long-running jobs on this node.",
    SHUTDOWN: "Drain running jobs and shut the node down / take it out of service.",
    UNKNOWN: "Not enough recent telemetry to judge this node.",
}


def derive_status(res: dict, consecutive_pos: int) -> tuple[str, list[str]]:
    """Map a model result to HEALTHY / WARNING / SHUTDOWN, with human-readable reasons."""
    st = res["current_status"]
    fatal = [o for o in st["observed_xid"] if o["xid"] in C.FATAL_XIDS]
    critical = [a for a in st["alerts"] if "CRITICAL" in a]
    reasons: list[str] = []
    H = res["horizon_minutes"]
    if not res.get("model_usable", True):          # model has no skill: trust only hard sensor/XID alerts
        reasons.append("Failure model has no predictive skill - status uses sensor/XID alerts only")
        reasons += [f"Fatal XID {o['xid']}: {o['description']}" for o in fatal] + critical
        if fatal or critical:
            return SHUTDOWN, reasons
        if st["alerts"]:
            return WARNING, reasons + [a for a in st["alerts"] if a not in reasons]
        return HEALTHY, []
    if res["prediction"] == 1:
        reasons.append(f"Model predicts a GPU failure within {H} min "
                       f"(risk {res['risk_score']}, seen {consecutive_pos}x in a row)")
    for o in fatal:
        reasons.append(f"Fatal XID {o['xid']}: {o['description']}")
    reasons += critical
    if fatal or critical or consecutive_pos >= C.SHUTDOWN_CONSECUTIVE:
        return SHUTDOWN, reasons
    if res["prediction"] == 1 or res["risk_level"] == "WATCH" or st["alerts"]:
        if res["risk_level"] == "WATCH":
            reasons.append(f"Risk score {res['risk_score']} is elevated (watch level)")
        reasons += [a for a in st["alerts"] if a not in reasons and "CRITICAL" not in a]
        return WARNING, reasons
    return HEALTHY, []


@dataclass
class HostState:
    buckets: "OrderedDict[int, dict]" = field(default_factory=OrderedDict)   # minute -> reading
    result: Optional[dict] = None
    status: str = UNKNOWN
    reasons: list = field(default_factory=list)
    consecutive_pos: int = 0
    last_eval_key: Optional[int] = None
    clean_minutes: int = 0
    last_clean_key: Optional[int] = None
    last_seen: float = 0.0
    history: deque = field(default_factory=lambda: deque(maxlen=180))


def _merge_xid(a, b):
    xs = []
    for v in (a, b):
        xs += [x for x in (list(v) if isinstance(v, (list, tuple)) else [v]) if x is not None and x > 0]
    return sorted(set(xs)) or None


class FleetMonitor:
    def __init__(self, predictor: FailurePredictor, horizon: int = C.MIN_HORIZON_MIN):
        self.p = predictor
        self.horizon = horizon
        self.hosts: dict[str, HostState] = {}
        self.lock = threading.RLock()

    # ---- feed readings ----------------------------------------------------------
    def ingest(self, hostname: str, readings: list[dict]) -> dict:
        """Add reading(s) for one node, re-run the model, return that node's report."""
        with self.lock:
            hs = self.hosts.setdefault(hostname, HostState())
            for r in readings:
                ts = pd.to_datetime(r["timestamp"], utc=True)
                key = int(ts.timestamp() // 60)
                old = hs.buckets.get(key)
                new = dict(r)
                if old is not None and pd.to_datetime(old["timestamp"], utc=True) > ts:
                    new = dict(old)                       # keep the later reading of the minute
                new["xid"] = _merge_xid(old.get("xid") if old else None, r.get("xid"))
                hs.buckets[key] = new
            newest = max(hs.buckets)
            for k in [k for k in hs.buckets if k < newest - C.BUFFER_MINUTES]:
                del hs.buckets[k]
            hs.last_seen = time.time()
            buf = [hs.buckets[k] for k in sorted(hs.buckets)]
            prev_status = hs.status

        if len(buf) < C.MIN_HISTORY_MIN:
            res, status, reasons = None, UNKNOWN, [f"Only {len(buf)} min of history so far"]
        else:
            res = self.p.predict(hostname, buf, self.horizon)
            with self.lock:
                if newest != hs.last_eval_key:            # count each minute once
                    hs.consecutive_pos = hs.consecutive_pos + 1 if res["prediction"] == 1 else 0
                    hs.last_eval_key = newest
                consec = hs.consecutive_pos
            status, reasons = derive_status(res, consec)
            with self.lock:                               # latch SHUTDOWN so it cannot flicker
                if status == SHUTDOWN:
                    hs.clean_minutes = 0
                elif prev_status == SHUTDOWN:
                    if newest != hs.last_clean_key:
                        hs.clean_minutes += 1
                        hs.last_clean_key = newest
                    if hs.clean_minutes < C.SHUTDOWN_CLEAR_MINUTES:
                        status = SHUTDOWN
                        reasons = [f"Latched: {hs.clean_minutes}/{C.SHUTDOWN_CLEAR_MINUTES} clean minutes "
                                   "since the shutdown condition"] + \
                                  [r for r in hs.reasons if not r.startswith("Latched")][:2]

        with self.lock:
            hs.result, hs.status, hs.reasons = res, status, reasons
            if res:
                hs.history.append({"timestamp": res["timestamp"], "risk_score": res["risk_score"],
                                   "status": status})
            return self.host_report(hostname)

    # ---- reports (all plain dicts, safe for json.dumps) -------------------------
    def _status_now(self, hs: HostState) -> tuple[str, list[str]]:
        if hs.last_seen and time.time() - hs.last_seen > C.STALE_SECONDS and not C.REPLAY_MODE:
            return UNKNOWN, [f"No telemetry for over {C.STALE_SECONDS}s"]
        return hs.status, hs.reasons

    def _summary(self, hostname: str, hs: HostState) -> dict:
        status, reasons = self._status_now(hs)
        r = hs.result
        temps = [g["core_temp_c"] for g in r["current_status"]["gpus"] if g["core_temp_c"] is not None] if r else []
        return {"hostname": hostname, "status": status, "reasons": reasons,
                "prediction": r["prediction"] if r else None,
                "prediction_label": r["prediction_label"] if r else None,
                "risk_score": r["risk_score"] if r else None,
                "risk_level": r["risk_level"] if r else None,
                "model_usable": r.get("model_usable") if r else None,
                "top_cause": r["expected_failure_causes"][0]["cause"] if r and r["expected_failure_causes"] else None,
                "hottest_gpu_c": max(temps) if temps else None,
                "data_timestamp": r["timestamp"] if r else None}

    def host_report(self, hostname: str) -> dict:
        """One node: summary fields + `detail` (the full model output) + risk history for charts."""
        with self.lock:
            hs = self.hosts[hostname]
            row = self._summary(hostname, hs)
            return {**row, "recommended_action": ACTIONS[row["status"]], "detail": hs.result,
                    "risk_history": list(hs.history)}

    def fleet(self, detail_for=(WARNING, SHUTDOWN)) -> dict:
        """Whole fleet: counts + one row per node, worst first. `detail` only for the given statuses."""
        with self.lock:
            rows = []
            for h, s in self.hosts.items():
                row = self._summary(h, s)
                row["recommended_action"] = ACTIONS[row["status"]]
                if row["status"] in detail_for:
                    row["detail"] = s.result
                    row["risk_history"] = list(s.history)
                rows.append(row)
        counts = {k: 0 for k in (HEALTHY, WARNING, SHUTDOWN, UNKNOWN)}
        for r in rows:
            counts[r["status"]] += 1
        order = {SHUTDOWN: 0, WARNING: 1, UNKNOWN: 2, HEALTHY: 3}
        rows.sort(key=lambda r: (order[r["status"]], -(r["risk_score"] or 0)))
        return {"generated_at": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
                "model": {"version": self.p.b["version"], "horizon_minutes": self.horizon,
                          "classes": {"0": "SYSTEM_OK", "1": "GPU_FAILURE"}},
                "total_hosts": len(rows), "counts": counts, "hosts": rows}

    def write_report(self, path: str | Path = C.OUT_DIR / "fleet_report.json") -> Path:
        """Atomically write the fleet report so a GUI that polls the file never reads half a file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.fleet(), indent=1, default=str))
        os.replace(tmp, path)
        return path
