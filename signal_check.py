"""Model-free check: do the sensors look different BEFORE a failure than at normal times?

    $env:FAILURE_XIDS = "63,74,61,64,48,79"
    python signal_check.py --data data/raw --colmap colmap_clusterwise.json

For every failure incident it takes the sensor readings that ended LEAD minutes before the incident
(LEAD = 5, 30, 60) and compares them with the same kind of window taken at random "normal" times
(at least 3 h away from any failure). For each signal it reports an AUC:
    0.50 = no difference (a model cannot use this signal)
    >0.5 / <0.5 = failures are higher / lower than normal; the further from 0.5 the more useful.
No training, no model - just the data. Use it to decide whether prediction is possible at all.
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from src import config as C
from src import features as F
from src.data_loader import load_telemetry

SIGNALS = ["core_mean", "core_max", "core_spread", "mem_mean", "mem_max", "core_mem_gap",
           "gpu_power_mean", "cpu_power_mean", "power_per_degree"]
LEADS = (5, 30, 60)
WIN, BASE = 10, 60               # minutes: "recent" window, and the baseline window before it
SAFE_MIN = 180                   # controls must be this far from any failure on the same host


def window_stats(v: np.ndarray, i: int, w: int = WIN, b: int = BASE):
    """v = regular series; i = index of the last row of the window; w / b = recent / baseline window in ROWS.
    Returns (level, change, std)."""
    if i < 0 or i - w - b < 0:
        return None
    recent, base = v[i - w + 1:i + 1], v[i - w - b + 1:i - w + 1]
    if np.isnan(recent).mean() > 0.3 or np.isnan(base).mean() > 0.3:
        return None
    return np.nanmean(recent), np.nanmean(recent) - np.nanmean(base), np.nanstd(recent)


def auc_p(a: np.ndarray, b: np.ndarray):
    if len(a) < 8 or len(b) < 8 or np.nanstd(np.r_[a, b]) == 0:
        return np.nan, np.nan
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    return u / (len(a) * len(b)), p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--colmap", default=None)
    ap.add_argument("--controls-per-event", type=int, default=30)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--quiet-hours", type=float, default=0,
                    help="only count a failure if the server had NO failure rows in the previous N hours "
                         "(true onsets, not flapping), and only use normal windows that are N h clear of any failure")
    ap.add_argument("--selftest-null", action="store_true",
                    help="move every event to a random time: all AUCs should then be ~0.5 (checks the method)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    rng = np.random.default_rng(a.seed)

    df = load_telemetry(a.data, a.colmap)
    step = max(F.infer_step(df), C.MIN_STEP_SECONDS)
    df = F.regularize(df, step)
    events = F.failure_events(df)
    df = F.add_signals(df)
    per = step / 60.0                      # minutes per row
    w = max(2, int(round(WIN / per)))      # recent window, rows
    b = max(4, int(round(BASE / per)))     # baseline window, rows
    n_ev = sum(len(v) for v in events.values())
    print(f"\n{len(df):,} rows, {df['hostname'].nunique()} servers, {n_ev} failure incidents on {len(events)} servers "
          f"(failure XIDs: {sorted(C.FAILURE_XIDS) if C.FAILURE_XIDS else 'all'})")
    if n_ev < 20:
        print("WARNING: fewer than 20 incidents - results below are only a rough hint.")

    series, tstamps, lab = {}, {}, {}
    for h, g in df.groupby("hostname", sort=False):
        g = g.sort_values("timestamp")
        tstamps[h] = g["timestamp"].to_numpy()
        series[h] = {s: g[s].to_numpy(dtype="float64") for s in SIGNALS}
        lab[h] = np.flatnonzero(g["label"].to_numpy() > 0)

    # event index per host (position of the incident start in that host's series)
    ev_idx = {}
    for h, ts in events.items():
        pos = np.searchsorted(tstamps[h], ts)
        if a.selftest_null:
            n = len(tstamps[h])
            pos = rng.integers(int(0.1 * n), int(0.95 * n), len(pos))
        if a.quiet_hours > 0 and not a.selftest_null:        # keep true onsets only
            q = int(round(a.quiet_hours * 60 / per))
            keep = [p for p in pos if not np.any((lab[h] < p) & (lab[h] >= p - q))]
            pos = np.array(keep, dtype=int)
        ev_idx[h] = pos

    n_ev = sum(len(v) for v in ev_idx.values())
    if a.quiet_hours > 0:
        print(f"quiet-hours {a.quiet_hours}: {n_ev} true-onset incidents kept")

    # candidate control positions: far from every failure of the same host
    def sample_controls(n_total):
        hosts = list(series)
        out = []
        tries = 0
        while len(out) < n_total and tries < n_total * 40:
            tries += 1
            h = hosts[rng.integers(len(hosts))]
            n = len(tstamps[h])
            if n < 200:
                continue
            i = int(rng.integers(w + b + 1, n))
            if h in ev_idx and np.any(np.abs(ev_idx[h] - i) * per < SAFE_MIN):
                continue
            if a.quiet_hours > 0:                               # not inside / right after / right before failures
                q, ahead = int(round(a.quiet_hours * 60 / per)), int(round(180 / per))
                if h in lab and np.any((lab[h] >= i - q) & (lab[h] <= i + ahead)):
                    continue
            out.append((h, i))
        return out
    controls = sample_controls(a.controls_per_event * max(n_ev, 1))

    rows = []
    for lead in LEADS:
        li = int(round(lead / per))
        for s in SIGNALS:
            E = [window_stats(series[h][s], p - li, w, b) for h, ps in ev_idx.items() for p in ps]
            Cn = [window_stats(series[h][s], i, w, b) for h, i in controls]
            E, Cn = [x for x in E if x], [x for x in Cn if x]
            for k, kind in enumerate(("level", "change", "variability")):
                ea = np.array([x[k] for x in E]); ca = np.array([x[k] for x in Cn])
                auc, p = auc_p(ea[~np.isnan(ea)], ca[~np.isnan(ca)])
                rows.append({"lead_min": lead, "signal": s, "kind": kind, "auc": auc, "p": p, "events": len(E)})
    res = pd.DataFrame(rows).dropna()
    res["strength"] = (res["auc"] - 0.5).abs()
    n_tests = len(res)
    res["significant"] = (res["p"] < 0.05 / max(n_tests, 1)) & (res["strength"] >= 0.15)

    pd.set_option("display.width", 140)
    print(f"\nTop differences (AUC 0.50 = no difference; {n_tests} comparisons, controls: {len(controls):,} normal windows)")
    print(res.sort_values("strength", ascending=False).head(12)
          [["lead_min", "signal", "kind", "auc", "p", "events", "significant"]].round(3).to_string(index=False))
    print("\nStrongest per lead time:")
    for lead, g in res.groupby("lead_min"):
        t = g.sort_values("strength", ascending=False).iloc[0]
        print(f"  {lead:>3} min before: {t.signal} ({t.kind}) AUC {t.auc:.2f}, p={t.p:.3g}, n={int(t.events)}")

    ok = res["p"] < 0.05 / max(n_tests, 1)
    best30 = res[(res["lead_min"] >= 30) & ok]["strength"].max() if ((res["lead_min"] >= 30) & ok).any() else 0
    print("\nVERDICT")
    if best30 >= 0.15:
        print("  STRONG: a single sensor already separates 'before a failure' from normal at 30+ min ahead.")
        print("  A model should work: train it.")
    elif best30 >= 0.05:
        print(f"  WEAK BUT REAL: statistically solid differences 30+ min ahead (best AUC {0.5 + best30:.2f} or {0.5 - best30:.2f}),")
        print("  but small. A model that combines many signals might reach useful accuracy; train and check the")
        print("  readiness numbers. Do not expect a great score.")
    elif res["significant"].any():
        print("  A difference exists only very close to the failure (5 min), not 30 min ahead: early warning at most.")
    else:
        print("  No sensor signal separates 'before a failure' from normal operation at any lead time.")
        print("  These failures do not leave a visible precursor in temperature / power in this data,")
        print("  so no model can predict them 30 min ahead from these columns. Report it as a data finding.")
    if n_ev < 60:
        print(f"  (only {n_ev} incidents: a real but weak signal could be missed - treat 'no signal' as 'none strong enough to see')")


if __name__ == "__main__":
    main()
