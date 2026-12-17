"""Replay recorded telemetry through the monitor as if it were live, writing the GUI report file.

    python -m src.replay --data data/raw --colmap colmap_clusterwise.json --speed 60

Every simulated minute it updates outputs/fleet_report.json (open it in your GUI to test).
speed=60 -> one recorded minute per real second. Failing nodes start `--lead` minutes before
their first failure so you can watch HEALTHY -> WARNING -> SHUTDOWN.
"""
from __future__ import annotations

import argparse
import logging
import time

import numpy as np
import pandas as pd

from . import config as C
from . import features as F
from .data_loader import load_telemetry
from .monitor import FleetMonitor
from .predictor import FailurePredictor

log = logging.getLogger("replay")


def rows_to_readings(g: pd.DataFrame) -> list[dict]:
    """Canonical wide rows -> the reading format the monitor/predictor expect."""
    def cols(p):
        return sorted([c for c in g.columns if c.startswith(p + "_")], key=lambda c: int(c.rsplit("_", 1)[1]))
    core, mem, gp, cp = cols("core_temp"), cols("mem_temp"), cols("gpu_power"), cols("cpu_power")
    f = lambda row, cs: [None if np.isnan(row[c]) else round(float(row[c]), 1) for c in cs]
    return [{"timestamp": r["timestamp"].strftime("%Y-%m-%dT%H:%M:%SZ"),
             "gpu_core_temp": f(r, core), "gpu_mem_temp": f(r, mem) or None,
             "gpu_power": f(r, gp) or None, "cpu_power": f(r, cp) or None,
             "xid": None if np.isnan(r["xid"]) else int(r["xid"])} for _, r in g.iterrows()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(C.DEMO_DATA_PATH))
    ap.add_argument("--colmap", default=None)
    ap.add_argument("--model", default=str(C.MODEL_PATH))
    ap.add_argument("--report", default=str(C.OUT_DIR / "fleet_report.json"))
    ap.add_argument("--speed", type=float, default=60.0, help="recorded minutes per real minute")
    ap.add_argument("--failing", type=int, default=3)
    ap.add_argument("--healthy", type=int, default=5)
    ap.add_argument("--lead", type=int, default=150, help="minutes before first failure to start")
    ap.add_argument("--warmup", type=int, default=90, help="minutes of history loaded up front")
    ap.add_argument("--minutes", type=int, default=None, help="stop after this many recorded minutes")
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    C.REPLAY_MODE = True                      # data timestamps are old: don't mark nodes stale

    rng = np.random.default_rng(a.seed)
    mon = FleetMonitor(FailurePredictor.load(a.model))
    df = load_telemetry(a.data, a.colmap)
    df = F.regularize(df, max(F.infer_step(df), C.MIN_STEP_SECONDS))
    events = F.failure_events(df)
    hosts_fail = list(events)[:a.failing]
    hosts_ok = [h for h in df["hostname"].unique() if h not in events]
    hosts_ok = list(rng.choice(hosts_ok, min(a.healthy, len(hosts_ok)), replace=False)) if hosts_ok else []

    streams = {}
    for h in hosts_fail + hosts_ok:
        g = df[df["hostname"] == h].sort_values("timestamp").reset_index(drop=True)
        if h in events:
            first = pd.Timestamp(events[h][0])
            t0, t_end = first - pd.Timedelta(minutes=a.lead + a.warmup), first + pd.Timedelta(minutes=5)
        else:
            t0 = g["timestamp"].iloc[int(rng.integers(0, max(len(g) - a.lead - a.warmup, 1)))]
            t_end = t0 + pd.Timedelta(minutes=a.lead + a.warmup + 5)
        streams[h] = g[(g["timestamp"] >= t0) & (g["timestamp"] <= t_end)].reset_index(drop=True)
    n_steps = max(len(g) for g in streams.values())
    log.info("Replaying %d failing + %d healthy nodes, %d steps", len(hosts_fail), len(hosts_ok), n_steps)

    for h, g in streams.items():                                   # warm-up history
        mon.ingest(h, rows_to_readings(g.iloc[:a.warmup]))
    stop = n_steps if a.minutes is None else min(n_steps, a.warmup + a.minutes)
    for i in range(a.warmup, stop):
        t = time.time()
        for h, g in streams.items():
            if i < len(g):
                mon.ingest(h, rows_to_readings(g.iloc[i:i + 1]))
        mon.write_report(a.report)
        fl = mon.fleet(detail_for=())
        log.info("min %3d  %s", i - a.warmup, fl["counts"])
        time.sleep(max(0.0, 60.0 / a.speed - (time.time() - t)))
    log.info("done. last report: %s", a.report)


if __name__ == "__main__":
    main()
