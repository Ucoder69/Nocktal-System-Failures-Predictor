"""nocktal agent: reads GPU telemetry on a server and prints one JSON line per sample.

Standard library only, so you can copy this single file to any GPU server:

    python agent.py --interval 10                    # JSON lines on stdout
    python agent.py --interval 10 --out feed/gpu01.jsonl
    python agent.py --interval 10 --xid              # also report NVIDIA XID errors from dmesg (needs root)

Every line is one reading in the format nocktal expects:

    {"hostname": "gpu01", "timestamp": "2026-12-17T10:00:00Z",
     "gpu_core_temp": [61, 63], "gpu_mem_temp": [70, 71], "gpu_power": [250.1, 247.9],
     "cpu_power": null, "xid": null}
"""
from __future__ import annotations

import argparse
import json
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone

SMI_FIELDS = "index,temperature.gpu,temperature.memory,power.draw"
SMI_CMD = ["nvidia-smi", f"--query-gpu={SMI_FIELDS}", "--format=csv,noheader,nounits"]
XID_RE = re.compile(r"NVRM: Xid \(PCI:[^)]*\): (\d+)")
MARKER = "---"

# Shell loop used for agentless monitoring over SSH (same output protocol as poll_once()).
REMOTE_LOOP = (
    "while true; do "
    f"nvidia-smi --query-gpu={SMI_FIELDS} --format=csv,noheader,nounits; "
    "dmesg 2>/dev/null | grep -a 'NVRM: Xid' | tail -n 20 | sed 's/^/XID /'; "
    f"echo {MARKER}; sleep {{interval}}; done"
)


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _num(s: str):
    try:
        return round(float(s.strip()), 1)
    except ValueError:                       # "[N/A]", "[Not Supported]", ""
        return None


def parse_block(lines: list[str], seen: set, hostname: str, first: bool = False) -> dict | None:
    """One nvidia-smi sample (+ optional `XID ...` lines) -> one reading. None if no GPU rows."""
    gpus: dict[int, tuple] = {}
    xids = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if ln.startswith("XID "):
            if ln in seen:
                continue
            seen.add(ln)
            m = XID_RE.search(ln)
            if m and not first:              # old messages present at start are not new events
                xids.append(int(m.group(1)))
            continue
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 4 and p[0].isdigit():
            gpus[int(p[0])] = (_num(p[1]), _num(p[2]), _num(p[3]))
    if not gpus:
        return None
    order = sorted(gpus)
    mem = [gpus[i][1] for i in order]
    return {"hostname": hostname, "timestamp": now_iso(),
            "gpu_core_temp": [gpus[i][0] for i in order],
            "gpu_mem_temp": mem if any(v is not None for v in mem) else None,
            "gpu_power": [gpus[i][2] for i in order],
            "cpu_power": None,
            "xid": max(xids) if xids else None}


def poll_once(hostname: str, seen: set, with_xid: bool, first: bool = False) -> dict | None:
    """Run nvidia-smi (and optionally dmesg) once on THIS machine."""
    out = subprocess.run(SMI_CMD, capture_output=True, text=True, timeout=20)
    if out.returncode != 0:
        raise RuntimeError((out.stderr or out.stdout).strip() or "nvidia-smi failed")
    lines = out.stdout.splitlines()
    if with_xid:
        try:
            d = subprocess.run(["dmesg"], capture_output=True, text=True, timeout=10).stdout
            lines += ["XID " + x for x in d.splitlines() if "NVRM: Xid" in x][-20:]
        except Exception:
            pass
    return parse_block(lines, seen, hostname, first)


def main(argv=None):
    ap = argparse.ArgumentParser(description="nocktal agent - print GPU telemetry as JSON lines")
    ap.add_argument("--interval", type=float, default=10, help="seconds between samples")
    ap.add_argument("--hostname", default=socket.gethostname())
    ap.add_argument("--out", default=None, help="append JSON lines to this file instead of stdout")
    ap.add_argument("--xid", action="store_true", help="also report NVIDIA XID errors from dmesg")
    ap.add_argument("--count", type=int, default=0, help="stop after N samples (0 = forever)")
    a = ap.parse_args(argv)
    seen: set = set()
    sink = open(a.out, "a", buffering=1, encoding="utf-8") if a.out else sys.stdout
    n, first = 0, True
    try:
        while True:
            try:
                r = poll_once(a.hostname, seen, a.xid, first)
                first = False
                if r:
                    sink.write(json.dumps(r) + "\n")
                    sink.flush()
            except FileNotFoundError:
                sys.exit("nvidia-smi not found: this machine has no NVIDIA driver / GPU.")
            except Exception as e:
                print(f"agent: {e}", file=sys.stderr)
            n += 1
            if a.count and n >= a.count:
                break
            time.sleep(a.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
