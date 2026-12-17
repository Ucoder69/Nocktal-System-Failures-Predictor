"""Build a small, reproducible training slice from the (huge) ClusterWise dataset.

DO NOT use `load_dataset("MachaParfait/ClusterWise")` - it downloads everything (~240 GB).
This reads only the label/timestamp/hostname columns to find failures, then copies out
+-48 h around each failing node plus healthy nodes (default 7x as many windows).

    python -m src.make_subset --source "hf://datasets/MachaParfait/ClusterWise/**/*.parquet" \
        --out data/raw
    python -m src.make_subset --source "/path/to/local/shards/*.parquet" --out data/raw

Set HF_TOKEN if the hub rate-limits you. Seed is fixed so the slice can be rebuilt.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import config as C
from . import features as F

log = logging.getLogger("subset")


def _merge(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def make_subset(source: str, out_dir: str | Path, colmap: dict | None = None, window_h: int = 48,
                ratio: int = 7, max_failing: int | None = None, seed: int = C.SEED) -> Path:
    cm = colmap or json.loads((C.ROOT / "colmap_clusterwise.json").read_text())
    ts, host, lab = cm["timestamp"], cm["hostname"], cm["label"]
    keep = [ts, host, lab, cm["xid"], *cm["core_temp"], *cm["mem_temp"], *cm["gpu_power"], *cm["cpu_power"]]
    con = duckdb.connect()
    if source.startswith("hf://"):
        con.execute("INSTALL httpfs; LOAD httpfs;")
        if os.getenv("HF_TOKEN"):
            con.execute(f"CREATE SECRET hf (TYPE HUGGINGFACE, TOKEN '{os.environ['HF_TOKEN']}')")
    src = f"read_parquet('{source}', hive_partitioning=true, union_by_name=true)"

    log.info("1/4 locating failure rows (reads only 3 columns)")
    fails = con.execute(f'SELECT "{host}" AS h, "{ts}" AS t FROM {src} WHERE "{lab}" > 0').df()
    if fails.empty:
        raise RuntimeError("No rows with label > 0 found. Check the label column / values first "
                           "(python -m src.workflow inspect --data <one shard>).")
    fails["h"] = fails["h"].astype(str)
    events = []                                   # first row of every failure incident
    for h, g in fails.groupby("h"):
        t = np.sort(g["t"].to_numpy())
        new = np.r_[True, np.diff(t) > np.timedelta64(C.EVENT_GAP_MIN, "m")]
        events += [(h, pd.Timestamp(x)) for x in t[new]]
    rng = np.random.default_rng(seed)
    if max_failing and len(events) > max_failing:
        events = [events[i] for i in sorted(rng.choice(len(events), max_failing, replace=False))]
    log.info("   %d failure incidents on %d hosts", len(events), len({h for h, _ in events}))

    w = pd.Timedelta(hours=window_h)
    wins = {}
    for h, t in events:
        wins.setdefault(h, []).append([t - w, t + w])

    log.info("2/4 sampling healthy hosts (x%d), same dates", ratio)
    all_hosts = con.execute(f'SELECT DISTINCT "{host}"::VARCHAR FROM {src}').df().iloc[:, 0].tolist()
    healthy = sorted(set(all_hosts) - set(fails["h"]))
    k = min(len(healthy), ratio * len(events))
    for h in rng.choice(healthy, k, replace=False) if k else []:
        _, t = events[int(rng.integers(0, len(events)))]
        wins.setdefault(str(h), []).append([t - w, t + w])

    rows = [(h, a, b) for h, iv in wins.items() for a, b in _merge(iv)]
    win = pd.DataFrame(rows, columns=["h", "t0", "t1"])
    con.register("win", win)

    log.info("3/4 copying %d windows to %s", len(win), out_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sensors = [f'CAST(s."{c}" AS FLOAT) AS "{c}"' for c in [*cm["core_temp"], *cm["mem_temp"],
                                                            *cm["gpu_power"], *cm["cpu_power"]]]
    sel = ", ".join([f's."{ts}" AS "{ts}"', f'CAST(s."{host}" AS VARCHAR) AS "{host}"',
                     f'CAST(s."{lab}" AS FLOAT) AS "{lab}"', f'CAST(s."{cm["xid"]}" AS FLOAT) AS "{cm["xid"]}"', *sensors])
    con.execute(f"""COPY (SELECT {sel} FROM {src} s
                    JOIN win w ON CAST(s."{host}" AS VARCHAR) = w.h AND s."{ts}" BETWEEN w.t0 AND w.t1)
                    TO '{out_dir}' (FORMAT PARQUET, PARTITION_BY ("{host}"), OVERWRITE_OR_IGNORE)""")
    size = sum(f.stat().st_size for f in out_dir.rglob("*.parquet")) / 1e6
    log.info("4/4 done: %.0f MB in %s (target 500-1000 MB; lower --max-failing / --ratio if bigger)",
             size, out_dir)
    return out_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default=str(C.DATA_DIR / "raw"))
    ap.add_argument("--colmap", default=None)
    ap.add_argument("--window-hours", type=int, default=48)
    ap.add_argument("--ratio", type=int, default=7)
    ap.add_argument("--max-failing", type=int, default=None)
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cm = json.loads(Path(a.colmap).read_text()) if a.colmap else None
    make_subset(a.source, a.out, cm, a.window_hours, a.ratio, a.max_failing, a.seed)


if __name__ == "__main__":
    main()
