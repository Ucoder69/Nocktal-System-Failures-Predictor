"""Load telemetry into one canonical wide format, plus a synthetic demo generator.

Canonical columns
-----------------
timestamp (datetime64, UTC, naive), hostname (str), label (int8, >0 = failure row),
xid (float, NaN when none), core_temp_<i>, mem_temp_<i>, gpu_power_<i>, cpu_power_<j>
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

from . import config as C

log = logging.getLogger(__name__)

SENSOR_PREFIXES = ("core_temp", "mem_temp", "gpu_power", "cpu_power")


def _nat(c: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", c)]


def detect_columns(columns) -> dict:
    """Guess the column mapping from names. Print it and override with --colmap if wrong."""
    cols = list(columns)
    low = {c: c.lower() for c in cols}

    def first(names):
        for c in cols:
            if low[c] in names:
                return c
        return None

    def many(pred):
        return sorted([c for c in cols if pred(low[c])], key=_nat)

    m = {
        "timestamp": first({"timestamp", "time", "datetime", "ts", "date_time"}),
        "hostname": first({"hostname", "host", "node", "node_id", "nodeid"}),
        "label": first({"label", "failure", "failed", "is_failure", "fail"}),
        "xid": first({"xid", "xid_code"}),
        "core_temp": many(lambda l: "temp" in l and "core" in l),
        "mem_temp": many(lambda l: "temp" in l and "mem" in l),
        "gpu_power": many(lambda l: "power" in l and "gpu" in l),   # p0_gpu0_power ...
        # ClusterWise: p0_power / p1_power are the CPU sockets
        "cpu_power": many(lambda l: ("power" in l and "cpu" in l) or re.fullmatch(r"p\d+_power", l)),
    }
    return m


def load_telemetry(path: str | Path, colmap: dict | str | Path | None = None) -> pd.DataFrame:
    """Read a parquet file / hive-partitioned folder / csv and return canonical format."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        raw = pd.read_csv(path)
        names = list(raw.columns)
    else:
        if path.is_dir() and not any(path.rglob("*.parquet")):
            raise SystemExit(f"No .parquet files in {path}. The slice build did not finish - "
                             "re-run:  python -m src.build_slice ...  and check it prints 'wrote <day>.parquet'.")
        dset = pads.dataset(str(path), format="parquet", partitioning="hive")
        names = dset.schema.names
        raw = None

    if isinstance(colmap, (str, Path)):
        colmap = json.loads(Path(colmap).read_text())
    m = {**detect_columns(names), **(colmap or {})}
    log.info("Column mapping used: %s", json.dumps(m, indent=1))

    missing = [k for k in ("timestamp", "hostname", "label") if not m.get(k)]
    if missing or not m.get("core_temp"):
        raise ValueError(
            f"Could not find required columns {missing or ['core_temp']}. "
            f"Columns in file: {names}. Pass --colmap colmap.json "
            "({'timestamp':..,'hostname':..,'label':..,'core_temp':[..],'mem_temp':[..],"
            "'gpu_power':[..],'cpu_power':[..],'xid':..})."
        )

    want = [m["timestamp"], m["hostname"], m["label"]]
    if m.get("xid"):
        want.append(m["xid"])
    for k in SENSOR_PREFIXES:
        want += list(m.get(k) or [])
    if raw is None:
        raw = dset.to_table(columns=list(dict.fromkeys(want))).to_pandas()
    else:
        raw = raw[list(dict.fromkeys(want))]

    out = pd.DataFrame()
    ts = raw[m["timestamp"]]
    if pd.api.types.is_numeric_dtype(ts):
        out["timestamp"] = pd.to_datetime(ts, unit="s", utc=True).dt.tz_convert(None)
    else:
        out["timestamp"] = pd.to_datetime(ts, utc=True).dt.tz_convert(None)
    out["hostname"] = raw[m["hostname"]].astype(str)
    out["label"] = (pd.to_numeric(raw[m["label"]], errors="coerce").fillna(0) > 0).astype("int8")
    out["xid"] = pd.to_numeric(raw[m["xid"]], errors="coerce") if m.get("xid") else np.nan
    out["xid"] = out["xid"].where(out["xid"] > 0)          # ClusterWise uses -1 for "no error"
    if C.FAILURE_XIDS:                                       # count only these XIDs as failures
        out["label"] = out["xid"].isin(C.FAILURE_XIDS).astype("int8")   # xid alone decides (scan used xid only)
    for prefix in SENSOR_PREFIXES:
        for i, col in enumerate(m.get(prefix) or []):
            out[f"{prefix}_{i}"] = pd.to_numeric(raw[col], errors="coerce").astype("float32")
    return out.sort_values(["hostname", "timestamp"]).reset_index(drop=True)


# ------------------------------------------------------------------------------
# Synthetic demo data (ONLY for smoke-testing the code path, never for results)
# ------------------------------------------------------------------------------
def make_demo_data(n_hosts: int = 60, days: int = 5, n_failing: int = 28,
                   n_gpus: int = 6, step_s: int = 60, seed: int = C.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = days * 24 * 3600 // step_s
    t0 = pd.Timestamp("2026-01-01")
    ts = t0 + pd.to_timedelta(np.arange(n) * step_s, unit="s")
    failing = set(rng.choice(n_hosts, n_failing, replace=False).tolist())
    kinds = ["thermal", "memory", "power", "cooling", "sudden"]
    kind_p = [0.30, 0.22, 0.18, 0.18, 0.12]
    frames = []
    for h in range(n_hosts):
        # job load: piecewise-constant utilisation
        load = np.empty(n)
        i = 0
        while i < n:
            L = int(rng.integers(20, 180) * 60 / step_s) or 1
            load[i:i + L] = rng.choice([0.05, 0.4, 0.8, 0.95], p=[.2, .2, .3, .3])
            i += L
        load = pd.Series(load).rolling(5, min_periods=1).mean().to_numpy()
        gpu_off = rng.normal(0, 1.5, n_gpus)
        core = 34 + 36 * load[:, None] + gpu_off + rng.normal(0, 1.2, (n, n_gpus))
        mem = core + 4 + 3 * load[:, None] + rng.normal(0, 1.0, (n, n_gpus))
        gpw = 45 + 235 * load[:, None] + rng.normal(0, 8, (n, n_gpus))
        cpw = 60 + 100 * load[:, None] + rng.normal(0, 6, (n, 2))
        label = np.zeros(n, dtype=np.int8)
        xid = np.full(n, np.nan)
        end = n

        # harmless transient spikes on healthy and failing hosts (false-alarm bait)
        for _ in range(int(rng.integers(2, 6))):
            s = int(rng.integers(0, n - 30)); g = int(rng.integers(0, n_gpus))
            core[s:s + 10, g] += rng.uniform(6, 12)

        if h in failing:
            tf = int(rng.uniform(0.15, 0.97) * n)
            kind = rng.choice(kinds, p=kind_p)
            g = int(rng.integers(0, n_gpus))
            ramp = int(rng.integers(40, 150) * 60 / step_s)
            a = max(tf - ramp, 0)
            u = np.linspace(0, 1, tf - a)
            if kind == "thermal":
                core[a:tf, g] += 26 * u ** 2
                mem[a:tf, g] += 12 * u ** 2
                code = 79
            elif kind == "memory":
                mem[a:tf, g] += 20 * u ** 1.5
                core[a:tf, g] += 3 * u
                xid[tf - len(u) // 5:tf] = np.where(rng.random(len(u) // 5) < 0.4, 63, np.nan)
                code = 48
            elif kind == "power":
                gpw[a:tf, g] += rng.normal(0, 1, tf - a) * (6 + 45 * u) + 25 * u
                cpw[a:tf] += rng.normal(0, 1, (tf - a, 2)) * (3 + 20 * u[:, None])
                code = 62
            elif kind == "cooling":
                a2 = max(tf - 3 * int(3600 / step_s), 0)
                u2 = np.linspace(0, 1, tf - a2)
                core[a2:tf, g] += 17 * u2
                mem[a2:tf, g] += 9 * u2
                code = 79
            else:  # sudden - no precursor, cannot be predicted
                code = 79
            label[tf:tf + 5] = 1
            xid[tf:tf + 5] = code
            end = min(tf + 5, n)
        df = pd.DataFrame({"timestamp": ts[:end], "hostname": f"node{h:04d}", "label": label[:end],
                           "xid": xid[:end]})
        for i in range(n_gpus):
            df[f"core_temp_{i}"] = core[:end, i].astype("float32")
            df[f"mem_temp_{i}"] = mem[:end, i].astype("float32")
            df[f"gpu_power_{i}"] = gpw[:end, i].astype("float32")
        for j in range(2):
            df[f"cpu_power_{j}"] = cpw[:end, j].astype("float32")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def to_clusterwise_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Rename canonical demo columns to the real ClusterWise column names."""
    out = {"timestamp": df["timestamp"].astype("datetime64[ms]"),
           "node_state": np.where(df["gpu_power_0"] > 100, "allocated", "idle"),
           "hostname": df["hostname"]}
    n = sum(c.startswith("core_temp_") for c in df.columns)
    for i in range(n):
        out[f"p{i // 3}_gpu{i % 3}_power"] = df[f"gpu_power_{i}"]
    out["p0_power"], out["p1_power"] = df["cpu_power_0"], df["cpu_power_1"]
    for i in range(n):
        out[f"gpu{i}_core_temp"] = df[f"core_temp_{i}"]
        out[f"gpu{i}_mem_temp"] = df[f"mem_temp_{i}"]
    out["yymmdd"] = df["timestamp"].dt.strftime("%y%m%d")
    out["label"] = df["label"].astype("float64")
    out["xid"] = df["xid"].astype("float64")
    return pd.DataFrame(out)


def write_demo_data(path: Path = C.DEMO_DATA_PATH, schema: str = "clusterwise", **kw) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = make_demo_data(**kw)
    if schema == "clusterwise":
        df = to_clusterwise_schema(df)
    df.to_parquet(path, index=False)
    return path
