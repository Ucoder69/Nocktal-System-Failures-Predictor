"""Feature engineering + target construction (shared by training and the API)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config as C

SIGNALS = ["core_mean", "core_max", "core_spread", "mem_mean", "mem_max", "core_mem_gap",
           "gpu_power_mean", "gpu_power_max", "cpu_power_mean", "power_per_degree"]
STATS = ("mean", "std", "min", "max")
SENSOR_RE = re.compile(r"(core_temp|mem_temp|gpu_power|cpu_power)_\d+")


def feature_names() -> list[str]:
    names = list(SIGNALS)
    for s in SIGNALS:
        for w in ("s", "l"):
            names += [f"{s}__{st}_{w}" for st in STATS]
        names += [f"{s}__trend", f"{s}__delta_s"]
    return names


def windows(step_s: int) -> dict[str, int]:
    return {"s": max(3, round(C.SHORT_WINDOW_MIN * 60 / step_s)),
            "l": max(6, round(C.LONG_WINDOW_MIN * 60 / step_s))}


# ---- cadence helpers ---------------------------------------------------------
def infer_step(df: pd.DataFrame) -> int:
    d = df.groupby("hostname", sort=False)["timestamp"].diff().dropna().dt.total_seconds()
    return max(1, int(round(d.median())))


def is_regular(df: pd.DataFrame, step_s: int) -> bool:
    d = df.groupby("hostname", sort=False)["timestamp"].diff().dropna().dt.total_seconds()
    return bool((d == step_s).mean() > 0.999)


def regularize(df: pd.DataFrame, step_s: int, max_ffill: int = 5) -> pd.DataFrame:
    """Put every host on a regular `step_s` grid (mean-resample, short gaps forward-filled)."""
    sensors = [c for c in df.columns if SENSOR_RE.fullmatch(c)]
    agg = {c: "mean" for c in sensors}
    agg.update(label="max", xid="max")
    parts = []
    for host, g in df.groupby("hostname", sort=False):
        r = g.set_index("timestamp").sort_index()[list(agg)].resample(f"{step_s}s").agg(agg)
        r[sensors] = r[sensors].ffill(limit=max_ffill)
        r["label"] = r["label"].fillna(0).astype("int8")
        r["hostname"] = host
        parts.append(r.reset_index())
    return pd.concat(parts, ignore_index=True)


# ---- signals and features ----------------------------------------------------
def _cols(df: pd.DataFrame, prefix: str) -> list[str]:
    cs = [c for c in df.columns if re.fullmatch(rf"{prefix}_\d+", c)]
    return sorted(cs, key=lambda c: int(c.rsplit("_", 1)[1]))


def add_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-GPU columns into GPU-count-independent node-level signals."""
    nan = pd.Series(np.nan, index=df.index, dtype="float64")
    core, mem, gp, cp = (_cols(df, p) for p in ("core_temp", "mem_temp", "gpu_power", "cpu_power"))
    out = df.copy()
    out["core_mean"] = df[core].mean(axis=1) if core else nan
    out["core_max"] = df[core].max(axis=1) if core else nan
    out["core_spread"] = (df[core].max(axis=1) - df[core].min(axis=1)) if core else nan
    out["mem_mean"] = df[mem].mean(axis=1) if mem else nan
    out["mem_max"] = df[mem].max(axis=1) if mem else nan
    out["core_mem_gap"] = out["mem_mean"] - out["core_mean"]
    out["gpu_power_mean"] = df[gp].mean(axis=1) if gp else nan
    out["gpu_power_max"] = df[gp].max(axis=1) if gp else nan
    out["cpu_power_mean"] = df[cp].mean(axis=1) if cp else nan
    out["power_per_degree"] = out["gpu_power_mean"] / out["core_mean"].clip(lower=1.0)
    return out


def build_features(df: pd.DataFrame, step_s: int) -> pd.DataFrame:
    """df: sorted by (hostname, timestamp), RangeIndex, regular grid, signals added.

    Rolling windows are computed over the whole frame, then the first n-1 rows of
    every host are masked to NaN so no window ever spans two hosts.
    """
    w = windows(step_s)
    pos = df.groupby("hostname", sort=False).cumcount().to_numpy()
    host = df["hostname"]
    out: dict[str, np.ndarray] = {}
    for s in SIGNALS:
        x = df[s].astype("float64")
        out[s] = x.to_numpy(np.float32)
        for k, n in w.items():
            r = x.rolling(n, min_periods=max(2, int(0.8 * n)))
            valid = pos >= n - 1
            for st in STATS:
                v = getattr(r, st)().to_numpy()
                out[f"{s}__{st}_{k}"] = np.where(valid, v, np.nan).astype(np.float32)
        out[f"{s}__trend"] = out[f"{s}__mean_s"] - out[f"{s}__mean_l"]
        out[f"{s}__delta_s"] = (x - x.groupby(host).shift(w["s"])).to_numpy(np.float32)
    return pd.DataFrame(out, index=df.index)[feature_names()]


# ---- targets -----------------------------------------------------------------
def failure_events(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """First timestamp of every failure incident, per host."""
    ev = {}
    f = df[df["label"] > 0]
    for host, g in f.groupby("hostname", sort=False):
        t = np.sort(g["timestamp"].to_numpy())
        new = np.r_[True, np.diff(t) > np.timedelta64(C.EVENT_GAP_MIN, "m")]
        ev[host] = t[new]
    return ev


def minutes_to_next_failure(df: pd.DataFrame, events: dict[str, np.ndarray]) -> np.ndarray:
    """Minutes from each row to the next failure incident strictly in its future (inf if none)."""
    ttf = np.full(len(df), np.inf)
    for host, idx in df.groupby("hostname", sort=False).indices.items():
        ev = events.get(host)
        if ev is None or len(ev) == 0:
            continue
        t = df["timestamp"].to_numpy()[idx]
        nxt = np.searchsorted(ev, t, side="right")
        ok = nxt < len(ev)
        d = np.full(len(idx), np.inf)
        d[ok] = (ev[nxt[ok]] - t[ok]) / np.timedelta64(1, "m")
        ttf[idx] = d
    return ttf


def last_row_features(df: pd.DataFrame, step_s: int) -> pd.DataFrame:
    """Features for ONLY the newest row of ONE host (fast path for live scoring).

    Mirrors build_features exactly: full-window requirement, min_periods = max(2, 0.8 n),
    sample std (ddof=1), delta over the short window.
    """
    w = windows(step_s)
    row: dict[str, float] = {}
    for s in SIGNALS:
        x = df[s].to_numpy(np.float64)
        n_all = len(x)
        row[s] = x[-1]
        means = {}
        for k, n in w.items():
            vals = {st: np.nan for st in STATS}
            if n_all >= n:
                win = x[-n:]
                ok = win[~np.isnan(win)]
                if len(ok) >= max(2, int(0.8 * n)):
                    vals = {"mean": ok.mean(), "std": ok.std(ddof=1), "min": ok.min(), "max": ok.max()}
            for st in STATS:
                row[f"{s}__{st}_{k}"] = vals[st]
            means[k] = vals["mean"]
        row[f"{s}__trend"] = means["s"] - means["l"]
        row[f"{s}__delta_s"] = x[-1] - x[-1 - w["s"]] if n_all > w["s"] else np.nan
    return pd.DataFrame([row])[feature_names()].astype(np.float32)
