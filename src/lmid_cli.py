"""LMID whole-server risk model: train, score, build the GUI report.

    python -m src.lmid_cli train  --data LMID/open_train [--shards 1 2 3 4 5 6]
    python -m src.lmid_cli holdout --data LMID/open_train --shards 1-30 --by-server 0.2      (recommended)
    python -m src.lmid_cli holdout --data LMID/open_train --shards 25-30 --train-shards 1-24   (shard hold-out; servers recur across shards!)
    python -m src.lmid_cli score  --input LMID/open_train/7.parquet            -> outputs/server_risk_report.json
    python -m src.lmid_cli score  --input my_samples.jsonl                     -> same, from your own collector
    python -m src.lmid_cli combine                                              -> outputs/gui_report.json (live + risk)
"""
import argparse
import json
import sys
from pathlib import Path

from . import lmid


def shard_list(tokens):
    """['1-24', '27'] -> [1..24, 27]"""
    out = []
    for t in tokens or []:
        for part in str(t).split(","):
            if "-" in part:
                a, b = part.split("-")
                out += list(range(int(a), int(b) + 1))
            elif part.strip():
                out.append(int(part))
    return out or None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lmid_cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train + validate (server-grouped CV) and save outputs/lmid_bundle.joblib")
    t.add_argument("--data", default="LMID/open_train")
    t.add_argument("--shards", nargs="*", help="e.g. 1-24 or 1 2 3")
    t.add_argument("--cache", default="lmid_feats")
    t.add_argument("--out-dir", default="outputs")
    h = sub.add_parser("holdout", help="honest test on shards the model never saw")
    h.add_argument("--data", default="LMID/open_train")
    h.add_argument("--shards", nargs="+", required=True, help="hold-out shards, e.g. 25-30")
    h.add_argument("--train-shards", nargs="*", help="training shards, used to drop servers that appear in both, e.g. 1-24")
    h.add_argument("--by-server", type=float, default=None, metavar="FRACTION",
                   help="RECOMMENDED: hold out this fraction of SERVERS (e.g. 0.2) from all given shards instead of whole shards")
    h.add_argument("--seed", type=int, default=7)
    h.add_argument("--bundle", default="outputs/lmid_bundle.joblib")
    h.add_argument("--cache", default="lmid_feats")
    h.add_argument("--out", default="outputs/lmid_holdout.json")
    s = sub.add_parser("score", help="score the latest sample of every server -> JSON report")
    s.add_argument("--input", required=True, help="a shard .parquet, or a .jsonl file with one sample per line")
    s.add_argument("--bundle", default="outputs/lmid_bundle.joblib")
    s.add_argument("--out", default="outputs/server_risk_report.json")
    s.add_argument("--max-servers", type=int, default=None, help="only the first N servers (quick demo)")
    c = sub.add_parser("combine", help="one file for the GUI: live monitor report + daily risk report")
    c.add_argument("--live", default="outputs/fleet_report.json")
    c.add_argument("--risk", default="outputs/server_risk_report.json")
    c.add_argument("--out", default="outputs/gui_report.json")
    a = ap.parse_args(argv)

    if a.cmd == "train":
        lmid.train(a.data, shard_list(a.shards), a.cache, a.out_dir)
    elif a.cmd == "holdout":
        from . import lmid_holdout
        if a.by_server:
            lmid_holdout.run_by_server(a.data, shard_list(a.shards), a.by_server, a.seed, a.cache)
            return
        lmid_holdout.run(a.data, shard_list(a.shards), a.bundle, a.cache, a.out, shard_list(a.train_shards))
    elif a.cmd == "score":
        if a.input.endswith(".jsonl"):
            pred = lmid.RiskPredictor.load(a.bundle)
            recs = [json.loads(l) for l in Path(a.input).read_text().splitlines() if l.strip()]
            raw = pred.records_to_frame(recs)
            rep = pred.report(raw, [r.get("hostname") for r in recs], [r.get("timestamp") for r in recs])
            lmid.write_json_atomic(rep, a.out)
        else:
            rep = lmid.score_parquet(a.input, a.bundle, a.out, a.max_servers)
        print(f"{rep['total_hosts']} servers -> {a.out}   counts: {rep['counts']}")
    elif a.cmd == "combine":
        out = {}
        for key, p in (("live", a.live), ("server_risk", a.risk)):
            out[key] = json.loads(Path(p).read_text()) if Path(p).exists() else None
        lmid.write_json_atomic(out, a.out)
        print(f"wrote {a.out} (live={'yes' if out['live'] else 'missing'}, server_risk={'yes' if out['server_risk'] else 'missing'})")


if __name__ == "__main__":
    sys.exit(main())
