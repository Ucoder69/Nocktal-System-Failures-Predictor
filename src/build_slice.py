"""Build the training slice from the ClusterWise days that contain failures.

Why this exists: one day = ~40M rows (4,626 nodes x 10 s) = 1.66 GB. We only need
 * the days with failures (found cheaply by scan_failures.py),
 * the failing nodes + a few healthy nodes on those days,
 * 20 sensor columns, averaged down to one row per minute.
Only the needed columns / row groups are fetched (HTTP range requests), never whole files,
and the run stops before it exceeds --budget-gb of transfer.

    python scan_failures.py                                   # once; writes outputs/failure_events.csv
    python -m src.build_slice --out data/raw --budget-gb 4.5
    python -m src.build_slice --source "data\\shards\\*\\*.parquet" --out data/raw   # local files
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import config as C

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
log = logging.getLogger("slice")
REPO = "MachaParfait/ClusterWise"


def open_pf(path: str) -> pq.ParquetFile:
    if path.startswith("hf://"):
        from huggingface_hub import HfFileSystem
        return pq.ParquetFile(HfFileSystem().open(path[len("hf://"):], "rb"))
    return pq.ParquetFile(path)


def list_files(source: str | None) -> dict[str, str]:
    """Local glob -> {name: path}. Without --source nothing is listed (no network call needed):
    the path is built from the day name, e.g. 20200107.parquet -> 202001/20200107.parquet."""
    return {Path(f).name: f for f in sorted(glob.glob(source))} if source else {}


def day_path(files: dict[str, str], day: str) -> str:
    return files.get(day) or f"hf://datasets/{REPO}/{day[:6]}/{day}"


def _col_bytes(md, rg: int, ix: dict, cols: list[str]) -> int:
    return sum(md.row_group(rg).column(ix[c]).total_compressed_size for c in cols)


def _read_rg(holder: list, path: str, rg: int, cols: list[str], tries: int = 6):
    """read_row_group that survives dropped connections: reopen the file and retry with back-off."""
    for i in range(tries):
        try:
            return holder[0].read_row_group(rg, columns=cols)
        except Exception as e:                      # IncompleteRead / timeouts / resets
            if i == tries - 1:
                raise
            wait = 5 * (i + 1)
            log.warning("    network error on row group %d (%s) - retry %d/%d in %ds",
                        rg, type(e).__name__, i + 1, tries - 1, wait)
            time.sleep(wait)
            holder[0] = open_pf(path)


def build_day(path: str, cm: dict, failing: set[str], all_failing_today: set[str], ratio: int,
              rng: np.random.Generator, step: int, budget_left_mb: float):
    """Return (DataFrame at `step` seconds, MB read) or (None, 0) if over budget."""
    pf = open_pf(path)
    holder = [pf]
    md, names = pf.metadata, pf.schema_arrow.names
    ix = {n: i for i, n in enumerate(names)}
    host_c, ts_c, lab_c, xid_c = cm["hostname"], cm["timestamp"], cm["label"], cm["xid"]
    sensors = [*cm["core_temp"], *cm["mem_temp"], *cm["gpu_power"], *cm["cpu_power"]]
    ident = [ts_c, host_c, lab_c, xid_c]

    # pass 1: which hosts live in which row group (hostname column only)
    per_rg, universe = [], set()
    for rg in range(md.num_row_groups):
        u = set(pc.unique(_read_rg(holder, path, rg, [host_c]).column(0)).to_pylist())
        per_rg.append(u)
        universe |= u
    healthy_pool = sorted(universe - all_failing_today)
    k = min(len(healthy_pool), ratio * len(failing))
    healthy = set(rng.choice(healthy_pool, k, replace=False).tolist()) if k else set()
    chosen = failing | healthy
    need = [rg for rg in range(md.num_row_groups) if per_rg[rg] & chosen]

    day_sensor_mb = sum(_col_bytes(md, rg, ix, sensors) for rg in range(md.num_row_groups)) / 1e6
    est_mb = sum(_col_bytes(md, rg, ix, sensors + ident) for rg in need) / 1e6
    log.info("  %d failing + %d healthy hosts -> %d/%d row groups, ~%.0f MB to fetch (sensor columns of the "
             "whole day: %.0f MB)", len(failing), len(healthy), len(need), md.num_row_groups, est_mb, day_sensor_mb)
    if est_mb > budget_left_mb:
        log.warning("  skipped: needs %.0f MB but only %.0f MB of budget left", est_mb, budget_left_mb)
        return None, 0.0

    chosen_arr = pa.array(sorted(chosen))
    parts = []
    for rg in need:
        t = _read_rg(holder, path, rg, ident + sensors)
        t = t.filter(pc.is_in(t[host_c], value_set=chosen_arr))
        parts.append(t.to_pandas())
    df = pd.concat(parts, ignore_index=True)

    # average 10 s -> `step` s so the slice is ~6x smaller (the model works on 1-minute rows anyway)
    df[ts_c] = pd.to_datetime(df[ts_c]).dt.floor(f"{step}s")
    agg = {c: "mean" for c in sensors}
    agg[lab_c] = "max"
    agg[xid_c] = "max"
    out = df.groupby([host_c, ts_c], sort=True).agg(agg).reset_index()
    out[sensors] = out[sensors].astype("float32")
    out[lab_c] = out[lab_c].astype("float32")
    out[xid_c] = out[xid_c].astype("float32")
    return out[[ts_c, host_c, lab_c, xid_c, *sensors]], est_mb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", default=None, help="local glob of day files; default = Hugging Face repo")
    ap.add_argument("--events", default=str(C.OUT_DIR / "failure_events.csv"), help="output of scan_failures.py")
    ap.add_argument("--out", default=str(C.DATA_DIR / "raw"))
    ap.add_argument("--colmap", default=None)
    ap.add_argument("--days", nargs="*", default=None, help="day file names, e.g. 20200101.parquet")
    ap.add_argument("--max-days", type=int, default=6)
    ap.add_argument("--min-failing-hosts", type=int, default=3)
    ap.add_argument("--max-failing-per-day", type=int, default=150,
                    help="days with thousands of failing nodes (fleet-wide events) are sampled down")
    ap.add_argument("--ratio", type=int, default=7, help="healthy hosts per failing host")
    ap.add_argument("--budget-gb", type=float, default=4.5, help="stop before fetching more than this")
    ap.add_argument("--step", type=int, default=C.MIN_STEP_SECONDS)
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    cm = json.loads(Path(a.colmap or C.ROOT / "colmap_clusterwise.json").read_text())
    ev = pd.read_csv(a.events)
    ev["hostname"] = ev["hostname"].astype(str)
    if C.FAILURE_XIDS:                                   # only XIDs that count as failures
        fail_ev = ev[ev["xid"].isin(C.FAILURE_XIDS)]
    else:
        fail_ev = ev
    per_day = fail_ev.groupby("file")["hostname"].nunique().sort_values(ascending=False)
    per_day = per_day[per_day >= a.min_failing_hosts]
    days = a.days or list(per_day.index[:a.max_days])
    files = list_files(a.source)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    spent, kept = 0.0, []
    for d in days:
        if a.source and d not in files:
            log.warning("%s not found in source, skipped", d)
            continue
        if (out / d).exists():
            log.info("%s: already built, skipping (delete data/raw to rebuild)", d)
            kept.append(d)
            continue
        failing = set(fail_ev.loc[fail_ev["file"] == d, "hostname"])
        every = set(ev.loc[ev["file"] == d, "hostname"])
        log.info("%s: %d failing hosts", d, len(failing))
        if len(failing) > a.max_failing_per_day:          # mass-event days: keep a random sample
            failing = set(rng.choice(sorted(failing), a.max_failing_per_day, replace=False).tolist())
            log.info("  capped to %d failing hosts (--max-failing-per-day)", len(failing))
        try:
            df, mb = build_day(day_path(files, d), cm, failing, every, a.ratio, rng, a.step,
                               a.budget_gb * 1000 - spent)
        except Exception as e:                            # one bad day must not lose the others
            log.error("  %s failed (%s: %s) - skipped, re-run the same command to retry it",
                      d, type(e).__name__, str(e)[:120])
            continue
        if df is None:
            continue
        df.to_parquet(out / d, index=False)
        spent += mb
        kept.append(d)
        log.info("  wrote %s: %d rows | fetched so far %.2f GB", d, len(df), spent / 1000)
    size = sum(f.stat().st_size for f in out.glob("*.parquet")) / 1e6
    log.info("done: %d day(s) %s | slice on disk %.0f MB | fetched ~%.2f GB", len(kept), kept, size, spent / 1000)
    if not kept:
        raise SystemExit("Nothing written - check --events / --source / --budget-gb")


if __name__ == "__main__":
    main()
