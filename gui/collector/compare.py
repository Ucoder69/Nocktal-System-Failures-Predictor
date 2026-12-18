"""Distribution comparison against LMID training shards. Diagnostic only: it NEVER changes a sensor value.

For each channel we compare quantiles (min, p5, median, p95, max, spread) of this machine's normalized readings
with quantiles pooled from many rows of several LMID shards. A scale gap is only labelled a "possible unit
mismatch" when it is large AND close to a recognised unit factor (1e3, 1e6, 1024^n, 100, 512, ...); otherwise a
gap is attributed to hardware capacity/workload. Neither is proof: units are verified only from documentation.
"""
from __future__ import annotations

import glob
import math
from pathlib import Path
from typing import Optional

import numpy as np

from .units import REGISTRY

KNOWN_FACTORS = {"1e3 (kilo/milli)": 1e3, "1e6 (mega/micro)": 1e6, "1e9 (giga)": 1e9, "1024 (KiB<->B)": 1024.0,
                 "1024^2 (MiB<->B)": 1024.0 ** 2, "1024^3 (GiB<->B)": 1024.0 ** 3, "100 (fraction<->percent)": 100.0,
                 "512 (sector<->byte)": 512.0, "60 (min<->s)": 60.0, "1.8 (C<->F scale)": 1.8}


def parse_series(s) -> np.ndarray:
    if isinstance(s, (list, tuple, np.ndarray)):
        a = np.asarray(s, dtype=float)
    elif isinstance(s, str) and s:
        a = np.array([float(x) if x.strip() not in ("", "None", "null", "nan") else np.nan for x in s.split(",")])
    else:
        return np.array([])
    return a[np.isfinite(a)]


def dist_stats(a) -> Optional[dict]:
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return None
    q = np.percentile(a, [5, 25, 50, 75, 95])
    return dict(n=int(len(a)), min=float(a.min()), p5=float(q[0]), median=float(q[2]), p95=float(q[4]), max=float(a.max()),
                mean=float(a.mean()), std=float(a.std()), iqr=float(q[3] - q[1]))


def lmid_reference(path: str, channels, rows_per_shard: int = 300, max_shards: int = 6, seed: int = 0,
                   max_points: int = 400_000) -> dict:
    """Pool values from random rows of up to `max_shards` evenly spaced shards. Returns {channel: stats} + meta."""
    import pyarrow.parquet as pq
    files = [path] if str(path).endswith(".parquet") else sorted(
        glob.glob(str(path) + "/*.parquet"), key=lambda x: int(Path(x).stem) if Path(x).stem.isdigit() else 0)
    if not files:
        raise FileNotFoundError(f"no .parquet files at {path}")
    pick = sorted({int(round(i)) for i in np.linspace(0, len(files) - 1, min(max_shards, len(files)))})
    rng = np.random.default_rng(seed)
    pooled = {c: [] for c in channels}
    rows_used = 0
    for i in pick:
        pf = pq.ParquetFile(files[i])
        cols = [c for c in channels if c in pf.schema_arrow.names]
        if not cols or pf.metadata.num_rows == 0:
            continue
        rgs = rng.permutation(pf.num_row_groups)
        got = 0
        for g in rgs:
            df = pf.read_row_group(int(g), columns=cols).to_pandas()
            take = min(len(df), rows_per_shard - got)
            if take <= 0:
                break
            df = df.iloc[rng.choice(len(df), size=take, replace=False)] if take < len(df) else df
            for c in cols:
                for s in df[c]:
                    a = parse_series(s)
                    if len(a):
                        pooled[c].append(a)
            got += take
        rows_used += got
    out = {}
    for c, arrs in pooled.items():
        if arrs:
            allv = np.concatenate(arrs)
            if len(allv) > max_points:
                allv = rng.choice(allv, max_points, replace=False)
            st = dist_stats(allv)
            st["row_mean_median"] = float(np.median([a.mean() for a in arrs]))
            out[c] = st
    return {"channels": out, "shards_used": [Path(files[i]).name for i in pick], "rows_used": rows_used}


def _nearest_factor(r: float):
    """All recognised unit factors within ~20 % of the ratio. Decimal and binary factors (1e9 vs 1024^3) differ by
    only 7 %, which a distribution comparison cannot resolve, so every candidate is listed instead of picking one."""
    if not (r > 0 and math.isfinite(r)):
        return None
    for lr, side in ((r, "real is larger"), (1 / r, "real is smaller")):
        hits = sorted((abs(math.log10(lr) - math.log10(f)), name) for name, f in KNOWN_FACTORS.items()
                      if abs(math.log10(lr) - math.log10(f)) < 0.08)
        if hits:
            return " or ".join(n for _, n in hits), side
    return None


def classify(real: Optional[dict], ref: Optional[dict]) -> dict:
    """Verdict for one channel. Pure function (tested without any Parquet file)."""
    if real is None or real["n"] < 5:
        return {"verdict": "insufficient_data", "explanation": "fewer than 5 readings from this machine"}
    if ref is None:
        return {"verdict": "no_reference", "explanation": "channel not present in the sampled LMID rows"}
    rm, fm = real["median"], ref["median"]
    overlap = real["p95"] >= ref["p5"] and real["p5"] <= ref["p95"]
    if rm == 0 and fm == 0:
        return {"verdict": "consistent", "explanation": "both medians are 0", "ratio": None}
    ratio = (rm / fm) if fm not in (0,) else None
    inside = ref["p5"] <= rm <= ref["p95"]
    decades = abs(math.log10(abs(rm) / abs(fm))) if rm and fm and ratio and ratio > 0 else None
    if inside:
        return {"verdict": "consistent", "ratio": ratio,
                "explanation": "median lies inside the LMID 5th-95th percentile band (scale compatible; this is not a unit proof)"}
    if decades is None:
        return {"verdict": "different_scale", "ratio": ratio,
                "explanation": "one side is zero/constant while the other is not; cannot infer a unit relation"}
    if decades >= 1.5 and not (ref["min"] <= rm <= ref["max"]):
        nf = _nearest_factor(ratio)
        if nf:
            return {"verdict": "possible_unit_mismatch", "ratio": ratio, "factor": nf[0],
                    "explanation": f"median is {ratio:.3g}x LMID ({nf[1]}), close to {nf[0]}; a unit difference is plausible. "
                                   "No value was changed. Confirm the unit from documentation before converting."}
        return {"verdict": "large_scale_gap", "ratio": ratio,
                "explanation": f"median is {ratio:.3g}x LMID, far outside LMID's range but not a recognised unit factor; "
                               "likely hardware capacity/workload, or an unrecognised unit. Not converted."}
    return {"verdict": "natural_difference" if overlap else "moderate_gap", "ratio": ratio,
            "explanation": "differs from the LMID median by less than ~30x: consistent with different hardware or workload"}


def compare_pipeline(pipeline, path: str, **kw) -> dict:
    chans = [c for c in pipeline.hist]
    ref = lmid_reference(path, chans, **kw)
    rows = []
    for c in chans:
        real = dist_stats(list(pipeline.hist[c]))
        res = classify(real, ref["channels"].get(c))
        spec = REGISTRY[c]
        rows.append({"channel": c, "unit": spec.canonical_unit, "lmid_unit_verified": spec.lmid_verified,
                     "real": real, "lmid": ref["channels"].get(c), **res})
    return {"shards_used": ref["shards_used"], "rows_used": ref["rows_used"], "channels": rows}


def print_comparison(res: dict):
    print(f"LMID reference: {res['rows_used']} rows from shards {', '.join(res['shards_used'])}")
    print(f"{'channel':<22}{'real med':>11}{'real p5-p95':>22}{'LMID med':>11}{'LMID p5-p95':>22}{'verdict':>24}")
    f = lambda x: "-" if x is None else f"{x:.4g}"
    for r in res["channels"]:
        rl, lm = r["real"], r["lmid"]
        rr = f"{f(rl['p5'])}..{f(rl['p95'])}" if rl else "-"
        ll = f"{f(lm['p5'])}..{f(lm['p95'])}" if lm else "-"
        print(f"{r['channel']:<22}{f(rl and rl['median']):>11}{rr:>22}{f(lm and lm['median']):>11}{ll:>22}{r['verdict']:>24}")
    flagged = [r for r in res["channels"] if r["verdict"] in ("possible_unit_mismatch", "large_scale_gap")]
    for r in flagged:
        print(f"  ! {r['channel']}: {r['explanation']}")
    print("No value was modified. Units are 'verified' only from documentation; a distribution match never proves compatibility.")
