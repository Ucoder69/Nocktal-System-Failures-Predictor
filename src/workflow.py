"""Command-line entry point.

    python -m src.workflow demo-data                 # synthetic data, smoke test only
    python -m src.workflow train --data data/raw     # train (parquet file / folder / csv)
    python -m src.workflow predict --input req.json   # one node -> JSON report
    python -m src.replay                             # simulate live data -> outputs/fleet_report.json
    python -m src.workflow sample-request            # write outputs/sample_request.json
"""
from __future__ import annotations

import argparse
import json
import logging

from . import config as C


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo-data", help="write synthetic demo telemetry")
    d.add_argument("--schema", choices=["clusterwise", "canonical"], default="clusterwise")

    i = sub.add_parser("inspect", help="look at one real shard: schema, label/xid values, cadence")
    i.add_argument("--data", required=True)

    t = sub.add_parser("train", help="train the failure models")
    t.add_argument("--data", default=str(C.DEMO_DATA_PATH))
    t.add_argument("--colmap", default=None, help="JSON file overriding column detection")
    t.add_argument("--horizons", type=int, nargs="+", default=C.HORIZONS_MIN)
    t.add_argument("--seed", type=int, default=C.SEED)
    t.add_argument("--no-sanity", action="store_true", help="skip shuffled-label check")

    pr = sub.add_parser("predict", help="one node: readings JSON in -> report JSON out")
    pr.add_argument("--input", required=True, help='{"hostname":..., "horizon_minutes":30, "readings":[...]}')
    pr.add_argument("--out", default=None, help="write the report here instead of printing")

    r = sub.add_parser("sample-request", help="write an example /predict payload")
    r.add_argument("--data", default=str(C.DEMO_DATA_PATH))
    r.add_argument("--minutes", type=int, default=90)

    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if a.cmd == "demo-data":
        from .data_loader import write_demo_data
        print("wrote", write_demo_data(schema=a.schema))
    elif a.cmd == "inspect":
        import pyarrow.dataset as pads
        import pandas as pd
        ds = pads.dataset(a.data, format="parquet", partitioning="hive")
        print("columns:", ds.schema.names)
        want = [c for c in ("timestamp", "hostname", "label", "xid", "node_state") if c in ds.schema.names]
        df = ds.to_table(columns=want).to_pandas()
        print("rows:", len(df), "| hosts:", df["hostname"].nunique() if "hostname" in df else "?")
        if "label" in df:
            print("label values:\n", df["label"].value_counts(dropna=False).head(10))
            bad = df[df["label"].fillna(0) > 0]["hostname"].nunique()
            print("hosts with label>0 in this file:", bad)
        if "xid" in df:
            print("xid values:\n", df["xid"].value_counts(dropna=False).head(15))
        if "node_state" in df:
            print("node_state values:\n", df["node_state"].value_counts(dropna=False).head(10))
        if {"timestamp", "hostname"} <= set(df):
            d = df.sort_values(["hostname", "timestamp"]).groupby("hostname")["timestamp"].diff().dropna()
            print("sampling interval (median):", d.median())
    elif a.cmd == "train":
        from .train import run_training
        m = run_training(a.data, colmap=a.colmap, horizons=a.horizons, seed=a.seed,
                         sanity=not a.no_sanity)
        print(json.dumps(m, indent=2))
    elif a.cmd == "predict":
        from .predictor import FailurePredictor
        req = json.loads(open(a.input).read())
        rep = FailurePredictor.load().predict(req["hostname"], req["readings"], req.get("horizon_minutes", 30))
        txt = json.dumps(rep, indent=1)
        open(a.out, "w").write(txt) if a.out else print(txt)
    elif a.cmd == "sample-request":
        from .data_loader import load_telemetry
        df = load_telemetry(a.data)
        host = df.loc[df["label"] > 0, "hostname"].iloc[0]
        g = df[df["hostname"] == host]
        tf = g.loc[g["label"] > 0, "timestamp"].min()
        g = g[(g["timestamp"] < tf - __import__("pandas").Timedelta(minutes=20)) &
              (g["timestamp"] >= tf - __import__("pandas").Timedelta(minutes=20 + a.minutes))]
        cols = lambda p: sorted([c for c in g.columns if c.startswith(p + "_")],
                                key=lambda c: int(c.rsplit("_", 1)[1]))
        readings = []
        for _, row in g.iterrows():
            readings.append({
                "timestamp": row["timestamp"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "gpu_core_temp": [round(float(row[c]), 1) for c in cols("core_temp")],
                "gpu_mem_temp": [round(float(row[c]), 1) for c in cols("mem_temp")],
                "gpu_power": [round(float(row[c]), 1) for c in cols("gpu_power")],
                "cpu_power": [round(float(row[c]), 1) for c in cols("cpu_power")],
                "xid": None if row["xid"] != row["xid"] else int(row["xid"])})
        out = C.OUT_DIR / "sample_request.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps({"hostname": str(host), "horizon_minutes": 30,
                                   "readings": readings}, indent=1))
        print("wrote", out)


if __name__ == "__main__":
    main()
