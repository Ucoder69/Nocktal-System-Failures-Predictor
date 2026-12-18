"""Telemetry agent: collects this machine's metrics and sends them to the Nocktal console.

    python agent.py --token TOKEN                              # console on this machine
    python agent.py --token TOKEN --url http://10.0.0.5:8800   # console on another machine
    python agent.py --dry-run                                  # collect a few readings, send nothing
    python agent.py --diagnostics                              # sensor/unit report, no console needed
    python agent.py --diagnostics --json report.json           # ...and export it
    python agent.py --dry-run --compare ..\\LMID\\open_train     # distribution comparison with LMID shards

The operating system (Windows, Linux, macOS) is detected automatically. Needs `pip install psutil`; everything else
is optional (see setup.md). Copy `agent.py` AND the `collector/` folder to the server.
Channels it can read depend on the OS and hardware; the console needs at least 10 channels with 5+ readings each.
Unavailable sensors are reported with a reason and never replaced by zeros or estimates. It sends no exception log.
"""
import argparse
import json
import socket
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from collector import create_collector  # noqa: E402
from collector.diagnostics import build_report, export_json, render_text, run_diagnostics  # noqa: E402
from collector.pipeline import KEEP, TelemetryPipeline  # noqa: E402


def post(url: str, token: str, sample: dict):
    req = urllib.request.Request(f"{url.rstrip('/')}/api/ingest/{token}", data=json.dumps(sample).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, r.read().decode()


# Backward-compatible names -------------------------------------------------------------------------------------
class Collector(TelemetryPipeline):
    """Old interface: Collector(scale) with .tick() and .sample(hostname). Now backed by the OS collectors."""

    def __init__(self, scale: dict | None = None, collector=None):
        super().__init__(collector or create_collector(), scale)


def read_channels() -> dict:
    """One normalized reading of every channel available right now (single shot; rate channels need two ticks)."""
    p = TelemetryPipeline(create_collector())
    time.sleep(1.0)
    p.tick()
    return {c: n.value for c, n in p.last.items() if n.value is not None}


def compare(shard: str, pipeline, **kw):
    from collector.compare import compare_pipeline, print_comparison
    res = compare_pipeline(pipeline, shard, **kw)
    print_comparison(res)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--token", help="agent token from 'Add server' in the console")
    ap.add_argument("--url", default="http://127.0.0.1:8800", help="console address")
    ap.add_argument("--hostname", default=socket.gethostname())
    ap.add_argument("--interval", type=float, default=60, help="seconds between readings (default 60)")
    ap.add_argument("--scale", action="append", default=[], metavar="CHANNEL=FACTOR",
                    help="manual override: multiply a channel AFTER normalization (reported as unverified; avoid)")
    ap.add_argument("--dry-run", action="store_true", help="collect a few readings, print a summary, send nothing")
    ap.add_argument("--compare", metavar="SHARD_OR_DIR", help="compare distributions with LMID .parquet shard(s); implies --dry-run")
    ap.add_argument("--diagnostics", action="store_true", help="print the sensor diagnostics report and exit (no console needed)")
    ap.add_argument("--json", metavar="FILE", help="with --diagnostics: also write the report as JSON")
    ap.add_argument("--diag-samples", type=int, default=3, help="readings taken for --diagnostics (default 3)")
    ap.add_argument("--diag-interval", type=float, default=2.0, help="seconds between --diagnostics readings (default 2)")
    a = ap.parse_args(argv)
    if a.compare:
        a.dry_run = True
    if not (a.dry_run or a.diagnostics) and not a.token:
        sys.exit("--token is required (create it with 'Add server' in the console)")
    scale = {k: float(v) for k, v in (s.split("=", 1) for s in a.scale)}
    pipe = TelemetryPipeline(create_collector(), scale)
    if a.diagnostics:
        rep = run_diagnostics(pipe, a.diag_samples, a.diag_interval, a.hostname)
        print(render_text(rep))
        if a.json:
            export_json(rep, a.json)
            print(f"\nJSON report written to {a.json}")
        return 0
    n = 6 if a.dry_run else None
    sent = 0
    while n is None or sent < n:
        time.sleep(min(a.interval, 2) if a.dry_run else a.interval)
        pipe.tick()
        sent += 1
        if a.dry_run:
            continue
        sample = pipe.sample(a.hostname)
        if not pipe.ready():
            print(f"collecting ({sent}/5 readings needed, {sum(1 for v in pipe.hist.values() if len(v) >= 5)}/10 channels ready)...")
            continue
        try:
            code, body = post(a.url, a.token, sample)
            print(f"{datetime.now():%H:%M:%S} sent {len(sample['sensors'])} channels -> HTTP {code}")
        except urllib.error.HTTPError as e:
            print(f"console refused the sample: HTTP {e.code} {e.read().decode()[:200]}")
        except OSError as e:
            print(f"cannot reach {a.url}: {e}")
    rep = build_report(pipe, a.hostname)
    s = rep["summary"]
    print(f"{rep['host']['os']}: {s['channels_with_readings']} channels available on this machine (console needs >= 10); "
          f"{s['unit_unverified_channels']}/37 channel units are UNVERIFIED against LMID.")
    for k, v in pipe.hist.items():
        print(f"  {k:<22} last {v[-1]:.4g}")
    print("Run `python agent.py --diagnostics` for the full per-channel report (sources, units, unavailable reasons).")
    if a.compare:
        compare(a.compare, pipe)
    return 0


if __name__ == "__main__":
    sys.exit(main())
