#!/usr/bin/env python3
"""Create a compact, streaming audit bundle from Alibaba LMID Parquet shards.

Usage:
  python lmid_audit_export.py path/to/open_train/1.parquet path/to/open_train/2.parquet

Requires: pyarrow, numpy (numpy is used only for quantiles if available; otherwise
Python statistics are used on a bounded reservoir sample).

The script does not infer or certify physical units. It summarizes the values,
columns, labels, timestamps, server identifiers, and exception token sequences
so that the schema and preprocessing can be audited without uploading 700 MB
Parquet files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import statistics
import zipfile
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Missing dependency. Install with: python -m pip install pyarrow") from exc

TOKEN_RE = re.compile(r"\b\d+\s*-\s*\d+\b")
NUMBER_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

SERVER_HINTS = ("server", "machine", "host", "instance", "node", "device")
LABEL_HINTS = ("label", "target", "failure", "fail", "anomaly", "is_down", "is_failed")
TIME_HINTS = ("timestamp", "time", "datetime", "date", "ts")
ID_FIELDS = {"input_ids", "input_time_diff"}


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "as_py"):
        return json_safe(value.as_py())
    return str(value)


def is_numeric_type(dtype: Any) -> bool:
    return pa.types.is_integer(dtype) or pa.types.is_floating(dtype) or pa.types.is_decimal(dtype)


def reservoir_add(sample: list[float], value: float, seen: int, cap: int, rng: random.Random) -> None:
    if len(sample) < cap:
        sample.append(value)
    else:
        j = rng.randrange(seen)
        if j < cap:
            sample[j] = value


def parse_numeric_sequence(value: Any) -> list[float]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            try:
                number = float(item)
                if math.isfinite(number):
                    out.append(number)
            except (TypeError, ValueError):
                pass
        return out
    text = str(value)
    result = []
    for match in NUMBER_RE.findall(text):
        try:
            number = float(match)
            if math.isfinite(number):
                result.append(number)
        except ValueError:
            pass
    return result


def qtile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    vals = sorted(values)
    pos = (len(vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(vals[lo])
    frac = pos - lo
    return float(vals[lo] * (1.0 - frac) + vals[hi] * frac)


def classify_columns(schema: Any) -> dict[str, list[str]]:
    names = schema.names
    numeric, event, server, labels, time_cols = [], [], [], [], []
    for field in schema:
        name = field.name
        lower = name.lower()
        if is_numeric_type(field.type):
            numeric.append(name)
        if lower in ID_FIELDS or ("input" in lower and ("id" in lower or "diff" in lower)):
            event.append(name)
        if any(hint in lower for hint in SERVER_HINTS):
            server.append(name)
        if any(hint in lower for hint in LABEL_HINTS):
            labels.append(name)
        if pa.types.is_timestamp(field.type) or pa.types.is_date(field.type) or any(hint in lower for hint in TIME_HINTS):
            time_cols.append(name)
    selected = list(dict.fromkeys(numeric + event + server + labels + time_cols))
    # Include a few likely string metadata columns even if names are unusual.
    for name in names:
        lower = name.lower()
        if lower in {"input_ids", "input_time_diff", "server_id", "machine_id", "host_id", "timestamp", "time"} and name not in selected:
            selected.append(name)
    return {"numeric": numeric, "event": event, "server": server, "labels": labels,
            "time": time_cols, "selected": selected}


def audit_one(path: Path, outdir: Path, sample_cap: int, example_cap: int, batch_size: int) -> dict[str, Any]:
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    groups = classify_columns(schema)
    available = set(schema.names)
    selected = [name for name in groups["selected"] if name in available]
    if not selected:
        selected = schema.names

    rng = random.Random(20261218)
    stats: dict[str, dict[str, Any]] = {}
    reservoirs: dict[str, list[float]] = {}
    seen_numeric: Counter[str] = Counter()
    sums: Counter[str] = Counter()
    sumsq: Counter[str] = Counter()
    mins: dict[str, float] = {}
    maxs: dict[str, float] = {}
    nulls: Counter[str] = Counter()
    nonnulls: Counter[str] = Counter()

    token_counts: Counter[str] = Counter()
    event_rows = 0
    event_nonempty_rows = 0
    gap_value_count = 0
    gap_min: float | None = None
    gap_max: float | None = None
    gap_sum = 0.0
    token_len_samples: list[int] = []
    gap_len_samples: list[int] = []
    alignment_mismatch_rows = 0
    examples: list[dict[str, Any]] = []
    row_sample: list[dict[str, Any]] = []
    label_counts: dict[str, Counter[str]] = {name: Counter() for name in groups["labels"]}
    server_unique: dict[str, set[str]] = {name: set() for name in groups["server"]}
    total_rows = 0

    # Restrict event fields by their semantic names where possible.
    ids_col = next((c for c in groups["event"] if c.lower() == "input_ids"), None)
    diff_col = next((c for c in groups["event"] if c.lower() == "input_time_diff"), None)

    for batch in pf.iter_batches(batch_size=batch_size, columns=selected):
        data = batch.to_pydict()
        n = batch.num_rows
        total_rows += n
        for name, values in data.items():
            for value in values:
                if value is None:
                    nulls[name] += 1
                else:
                    nonnulls[name] += 1
                if name in groups["numeric"] and value is not None:
                    try:
                        number = float(value)
                        if not math.isfinite(number):
                            continue
                        seen_numeric[name] += 1
                        sums[name] += number
                        sumsq[name] += number * number
                        mins[name] = number if name not in mins else min(mins[name], number)
                        maxs[name] = number if name not in maxs else max(maxs[name], number)
                        reservoir = reservoirs.setdefault(name, [])
                        reservoir_add(reservoir, number, seen_numeric[name], sample_cap, rng)
                    except (TypeError, ValueError, OverflowError):
                        pass
                if name in label_counts and value is not None:
                    label_counts[name][str(value)] += 1
                if name in server_unique and value is not None and len(server_unique[name]) < 100000:
                    server_unique[name].add(str(value))

        if ids_col:
            ids_values = data.get(ids_col, [None] * n)
            diffs_values = data.get(diff_col, [None] * n) if diff_col else [None] * n
            for ids_value, diff_value in zip(ids_values, diffs_values):
                event_rows += 1
                tokens = TOKEN_RE.findall(str(ids_value)) if ids_value is not None else []
                tokens = [re.sub(r"\s+", "", token) for token in tokens]
                if tokens:
                    event_nonempty_rows += 1
                    token_counts.update(tokens)
                gaps = parse_numeric_sequence(diff_value)
                if diff_value is not None:
                    gap_len_samples.append(len(gaps))
                if ids_value is not None:
                    token_len_samples.append(len(tokens))
                if diff_col and ids_value is not None and diff_value is not None and len(tokens) != len(gaps):
                    alignment_mismatch_rows += 1
                for gap in gaps:
                    gap_value_count += 1
                    gap_sum += gap
                    gap_min = gap if gap_min is None else min(gap_min, gap)
                    gap_max = gap if gap_max is None else max(gap_max, gap)
                if tokens and len(examples) < example_cap:
                    examples.append({
                        "input_ids": str(ids_value)[:4000],
                        "input_time_diff": json_safe(diff_value),
                        "token_count": len(tokens),
                        "time_diff_count": len(gaps),
                    })

        if len(row_sample) < 200:
            for i in range(min(n, 200 - len(row_sample))):
                row: dict[str, Any] = {}
                for name in selected:
                    value = data[name][i]
                    if name in groups["server"] and value is not None:
                        value = "sha256:" + hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:16]
                    row[name] = json_safe(value)
                row_sample.append(row)

    numeric_stats = []
    for name in groups["numeric"]:
        count = int(seen_numeric[name])
        sample = reservoirs.get(name, [])
        if count:
            mean = sums[name] / count
            variance = max(0.0, (sumsq[name] / count) - mean * mean)
            numeric_stats.append({
                "channel": name,
                "count": count,
                "null_count": int(nulls[name]),
                "min": mins[name],
                "max": maxs[name],
                "mean": mean,
                "std_population": math.sqrt(variance),
                "p01_sampled": qtile(sample, 0.01),
                "p05_sampled": qtile(sample, 0.05),
                "p25_sampled": qtile(sample, 0.25),
                "median_sampled": qtile(sample, 0.50),
                "p75_sampled": qtile(sample, 0.75),
                "p95_sampled": qtile(sample, 0.95),
                "p99_sampled": qtile(sample, 0.99),
                "quantiles_note": f"Approximate quantiles from reservoir sample of at most {sample_cap} values; min/max/mean/std use all non-null finite values.",
            })
        else:
            numeric_stats.append({"channel": name, "count": 0, "null_count": int(nulls[name])})

    result = {
        "file": path.name,
        "file_size_bytes": path.stat().st_size,
        "parquet": {"rows": pf.metadata.num_rows, "row_groups": pf.metadata.num_row_groups,
                    "created_by": pf.metadata.created_by},
        "schema": [{"name": f.name, "type": str(f.type), "nullable": f.nullable} for f in schema],
        "column_groups": groups,
        "rows_scanned": total_rows,
        "numeric_stats": numeric_stats,
        "null_counts": {name: int(nulls[name]) for name in selected},
        "nonnull_counts": {name: int(nonnulls[name]) for name in selected},
        "label_value_counts": {name: dict(counts) for name, counts in label_counts.items()},
        "server_identifier_cardinality_lower_bound": {name: len(values) for name, values in server_unique.items()},
        "exception_analysis": {
            "ids_column": ids_col,
            "time_diff_column": diff_col,
            "rows_with_exception_fields": event_rows,
            "rows_with_nonempty_exception_tokens": event_nonempty_rows,
            "token_count": int(sum(token_counts.values())),
            "unique_token_count": len(token_counts),
            "top_tokens": [{"token": token, "count": count} for token, count in token_counts.most_common(250)],
            "time_diff_value_count": gap_value_count,
            "time_diff_min": gap_min,
            "time_diff_max": gap_max,
            "time_diff_mean": gap_sum / gap_value_count if gap_value_count else None,
            "rows_with_token_gap_length_mismatch": alignment_mismatch_rows,
            "token_sequence_length_quantiles_sampled": {
                "p50": qtile([float(x) for x in token_len_samples], 0.50),
                "p95": qtile([float(x) for x in token_len_samples], 0.95),
                "max_in_sample": max(token_len_samples) if token_len_samples else None,
            },
            "time_gap_sequence_length_quantiles_sampled": {
                "p50": qtile([float(x) for x in gap_len_samples], 0.50),
                "p95": qtile([float(x) for x in gap_len_samples], 0.95),
                "max_in_sample": max(gap_len_samples) if gap_len_samples else None,
            },
            "example_sequences": examples,
            "important_note": "The token frequencies and numerical distributions do not reveal the semantic meaning or physical units by themselves.",
        },
        "sample_rows": row_sample,
    }
    return result


def write_outputs(results: list[dict[str, Any]], outdir: Path) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "lmid_audit.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    with (outdir / "lmid_sensor_stats.csv").open("w", newline="", encoding="utf-8") as f:
        rows = []
        for result in results:
            for stat in result["numeric_stats"]:
                rows.append({"file": result["file"], **stat})
        if rows:
            keys = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)

    token_totals: Counter[str] = Counter()
    for result in results:
        for item in result["exception_analysis"]["top_tokens"]:
            token_totals[item["token"]] += item["count"]
    with (outdir / "lmid_exception_tokens.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["token", "count"])
        for token, count in token_totals.most_common():
            writer.writerow([token, count])

    with (outdir / "lmid_example_sequences.jsonl").open("w", encoding="utf-8") as f:
        for result in results:
            for example in result["exception_analysis"]["example_sequences"]:
                f.write(json.dumps({"file": result["file"], **example}, ensure_ascii=False) + "\n")

    with (outdir / "README.txt").open("w", encoding="utf-8") as f:
        f.write(
            "LMID compact audit bundle\n"
            "=========================\n"
            "Files: lmid_audit.json, lmid_sensor_stats.csv, lmid_exception_tokens.csv,\n"
            "lmid_example_sequences.jsonl.\n\n"
            "Quantiles are sampled approximations; min/max/mean/std use all scanned\n"
            "finite numeric values. Server identifiers in sample_rows are SHA-256\n"
            "pseudonyms. This report does NOT prove physical units or explain the\n"
            "semantic meaning of exception tokens. Those require authoritative\n"
            "dataset documentation/preprocessing evidence.\n"
        )

    zip_path = outdir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(outdir.iterdir()):
            if p.is_file():
                zf.write(p, arcname=p.name)
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-audit LMID Parquet shards into a compact ZIP.")
    parser.add_argument("parquet", nargs="+", help="One or more open_train Parquet files")
    parser.add_argument("--out", default="lmid_audit_output", help="Output directory (default: lmid_audit_output)")
    parser.add_argument("--sample-cap", type=int, default=50000, help="Reservoir sample per numeric column (default: 50000)")
    parser.add_argument("--examples", type=int, default=100, help="Maximum exception sequence examples per shard")
    parser.add_argument("--batch-size", type=int, default=32768, help="Rows per streaming batch")
    args = parser.parse_args()

    outdir = Path(args.out).resolve()
    results = []
    for item in args.parquet:
        path = Path(item).expanduser().resolve()
        if not path.is_file():
            raise SystemExit(f"File not found: {path}")
        print(f"Auditing {path.name} ({path.stat().st_size / (1024**2):.1f} MiB)...", flush=True)
        result = audit_one(path, outdir, args.sample_cap, args.examples, args.batch_size)
        results.append(result)
        print(f"  rows={result['rows_scanned']:,}, columns={len(result['schema'])}, "
              f"numeric={len(result['column_groups']['numeric'])}, "
              f"exception tokens={result['exception_analysis']['unique_token_count']}", flush=True)

    zip_path = write_outputs(results, outdir)
    print("\nAudit complete.")
    print(f"Output directory: {outdir}")
    print(f"Upload this compact file: {zip_path}")


if __name__ == "__main__":
    main()
