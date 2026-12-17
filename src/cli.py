"""nocktal - live GPU-server health monitor and failure predictor (CLI).

    nocktal watch --demo                     # 6 simulated servers, nothing to install
    nocktal server add gpu01 --ssh me@10.0.0.5     # add a real server (agentless, over SSH)
    nocktal server add this-pc --local             # monitor the machine you are on
    nocktal server add gpu02 --file feed/gpu02.jsonl   # JSON lines written by `nocktal agent`
    nocktal watch                            # live table of every registered server
    nocktal status                           # print the last report once
    nocktal agent --interval 10              # run ON a server: print JSON lines

`watch` also writes outputs/fleet_report.json every refresh, which is what a GUI reads.
The server list lives in servers.json and is hot-reloaded: add a server while `watch` is running
(from another terminal, or from your GUI by editing the file) and it appears within seconds.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVERS_FILE = ROOT / "servers.json"
REPORT_FILE = ROOT / "outputs" / "fleet_report.json"
VERSION = "1.0"

BANNER = r"""
 _   _  ___   ____ _  _______  _    _
| \ | |/ _ \ / ___| |/ /_   _|/ \  | |
|  \| | | | | |   | ' /  | | / _ \ | |
| |\  | |_| | |___| . \  | |/ ___ \| |___
|_| \_|\___/ \____|_|\_\ |_/_/   \_\_____|
"""

# ------------------------------------------------------------------ server registry
def load_servers(path: Path = SERVERS_FILE) -> list[dict]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")).get("servers", [])
    except FileNotFoundError:
        return []
    except (json.JSONDecodeError, OSError):
        return None                                  # being written right now: keep the old list


def save_servers(servers: list[dict], path: Path = SERVERS_FILE) -> None:
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps({"servers": servers}, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# ------------------------------------------------------------------ data sources (threads)
class Feed:
    """Shared between source threads and the main loop."""
    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self.notes: dict[str, str] = {}              # server name -> last connection problem

    def push(self, host: str, reading: dict):
        self.q.put((host, reading))


def _src_local(spec, feed, stop):
    from . import agent
    seen, first = set(), True
    host = spec["name"]
    while not stop.is_set():
        try:
            r = agent.poll_once(host, seen, True, first)
            first = False
            if r:
                feed.push(host, r)
                feed.notes.pop(host, None)
        except FileNotFoundError:
            feed.notes[host] = "nvidia-smi not found on this machine"
        except Exception as e:
            feed.notes[host] = str(e)[:80]
        stop.wait(spec.get("interval", 10))


def _src_ssh(spec, feed, stop):
    from . import agent
    host, target = spec["name"], spec["target"]
    interval = max(1, int(spec.get("interval", 10)))
    remote = spec.get("command") or agent.REMOTE_LOOP.format(interval=interval)
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15",
           *(["-p", str(spec["port"])] if spec.get("port") else []),
           *(["-i", spec["key"]] if spec.get("key") else []), target, remote]
    backoff = 3
    while not stop.is_set():
        seen, first, block = set(), True, []
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        except FileNotFoundError:
            feed.notes[host] = "ssh client not found (install OpenSSH)"
            stop.wait(30)
            continue
        got = False
        try:
            for line in p.stdout:
                if stop.is_set():
                    break
                if line.strip() == agent.MARKER:
                    r = agent.parse_block(block, seen, host, first)
                    block, first = [], False
                    if r:
                        got = True
                        backoff = 3
                        feed.notes.pop(host, None)
                        feed.push(host, r)
                    else:
                        feed.notes[host] = "connected, but nvidia-smi returned no GPUs"
                else:
                    block.append(line)
        finally:
            p.terminate()
            err = (p.stderr.read() or "").strip().splitlines()
        if not got:
            feed.notes[host] = (err[-1] if err else "connection closed")[:80]
        stop.wait(backoff)
        backoff = min(backoff * 2, 60)


def _src_file(spec, feed, stop):
    """Tail one or more JSON-lines files (glob allowed). Host = line's `hostname`, else spec name / file stem."""
    host_default, pattern = spec["name"], spec["path"]
    pos: dict[str, int] = {}
    first = True
    while not stop.is_set():
        files = glob.glob(pattern)
        if not files:
            feed.notes[host_default] = f"file not found: {pattern}"
        for f in files:
            try:
                size = os.path.getsize(f)
                if f not in pos:                      # start with the last ~200 KB so history shows up
                    pos[f] = max(0, size - 200_000) if first else 0
                if size < pos[f]:
                    pos[f] = 0
                with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                    fh.seek(pos[f])
                    if pos[f] > 0:
                        fh.readline()                 # drop a possibly partial first line
                    while True:
                        line = fh.readline()
                        if not line or not line.endswith("\n"):
                            break
                        pos[f] = fh.tell()
                        try:
                            r = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        h = r.get("hostname") or (host_default if len(files) == 1 else Path(f).stem)
                        feed.push(h, r)
                        feed.notes.pop(host_default, None)
            except OSError as e:
                feed.notes[host_default] = str(e)[:80]
        first = False
        stop.wait(1.0)


def _src_stdin(feed, stop):
    """Lines of JSON on stdin, e.g.  ssh gpu01 python agent.py | nocktal watch --stdin"""
    for line in sys.stdin:
        if stop.is_set():
            break
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        feed.push(r.get("hostname", "stdin"), r)


def _src_demo(n, feed, stop, step_s=0.5):
    """Simulated servers; one simulated minute per `step_s` real seconds. `demo-03` slowly overheats."""
    import numpy as np
    rng = np.random.default_rng(7)
    from datetime import datetime, timedelta, timezone
    t = datetime.now(timezone.utc).replace(second=0, microsecond=0) - timedelta(minutes=40)
    hosts = [f"demo-{i + 1:02d}" for i in range(n)]
    off = {h: rng.normal(0, 1.5, 6) for h in hosts}
    load = {h: float(rng.choice([0.4, 0.8])) for h in hosts}
    minute = 0
    while not stop.is_set():
        for h in hosts:
            if rng.random() < 1 / 90:                       # job changes now and then
                load[h] = float(rng.choice([0.2, 0.4, 0.8, 0.95]))
            L = load[h]
            core = 34 + 36 * L + off[h] + rng.normal(0, 1.2, 6)
            mem = core + 4 + 3 * L + rng.normal(0, 1.0, 6)
            pw = 45 + 235 * L + rng.normal(0, 8, 6)
            if h == "demo-03" and minute > 50:               # cooling fault on GPU 0
                u = min((minute - 50) / 60, 1.0)
                core[0] += 26 * u ** 2
                mem[0] += 12 * u ** 2
            if h == "demo-05" and minute > 60:               # memory fault on GPU 2
                u = min((minute - 60) / 80, 1.0)
                mem[2] += 20 * u ** 1.5
            cpu = 60 + 100 * L + rng.normal(0, 6, 2)
            xid = 79 if (h == "demo-03" and minute == 115) else None
            feed.push(h, {"timestamp": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                          "gpu_core_temp": [round(float(x), 1) for x in core],
                          "gpu_mem_temp": [round(float(x), 1) for x in mem],
                          "gpu_power": [round(float(max(x, 0)), 1) for x in pw],
                          "cpu_power": [round(float(x), 1) for x in cpu], "xid": xid})
        t += timedelta(minutes=1)
        minute += 1
        stop.wait(step_s if minute > 40 else 0.02)     # 40 minutes of history are produced instantly


class SourceManager:
    """Starts/stops one thread per registered server; follows edits of servers.json."""
    def __init__(self, feed: Feed, path: Path):
        self.feed, self.path = feed, path
        self.running: dict[str, tuple[str, threading.Event]] = {}
        self.mtime = None
        self.specs: list[dict] = []

    def poll(self):
        try:
            m = self.path.stat().st_mtime
        except FileNotFoundError:
            m = None
        if m == self.mtime and self.running is not None and self.mtime is not None:
            return
        self.mtime = m
        specs = load_servers(self.path)
        if specs is None:
            self.mtime = None
            return
        self.specs = specs
        wanted = {json.dumps(s, sort_keys=True): s for s in specs}
        for key in list(self.running):
            if key not in wanted:
                self.running.pop(key)[1].set()
        for key, s in wanted.items():
            if key in self.running:
                continue
            fn = {"ssh": _src_ssh, "local": _src_local, "file": _src_file}.get(s.get("type"))
            if fn is None:
                self.feed.notes[s.get("name", "?")] = f"unknown server type {s.get('type')!r}"
                continue
            ev = threading.Event()
            threading.Thread(target=fn, args=(s, self.feed, ev), daemon=True).start()
            self.running[key] = (s["name"], ev)

    def stop(self):
        for _, ev in self.running.values():
            ev.set()


# ------------------------------------------------------------------ rendering
COL = {"HEALTHY": "32", "WARNING": "33", "SHUTDOWN": "1;31", "UNKNOWN": "90"}


def _c(text, code, on):
    return f"\033[{code}m{text}\033[0m" if on and code else text


def _fmt(v, nd=0, suf=""):
    return "-" if v is None else f"{v:.{nd}f}{suf}"


def render(rep: dict, last: dict, mon, feed: Feed, usable, color: bool, width: int, report_path) -> str:
    cnt = rep["counts"]
    mode = {True: "model + sensor/XID alerts", False: "sensor/XID alerts only (model has no skill)",
            None: "model + sensor/XID alerts (skill not verified)"}[usable]
    out = [f"{_c('NOCKTAL', '1;36', color)} v{VERSION}  |  {time.strftime('%Y-%m-%d %H:%M:%S')}  |  "
           f"horizon {rep['model']['horizon_minutes']} min  |  {mode}",
           f"servers {rep['total_hosts']}   " +
           "   ".join(_c(f"{k} {cnt[k]}", COL[k], color) for k in ("HEALTHY", "WARNING", "SHUTDOWN", "UNKNOWN")),
           ""]
    hdr = f"{'SERVER':<16}{'STATUS':<10}{'RISK':>6}  {'GPU°C':>6}{'MEM°C':>7}{'GPU W':>7}  {'XID':>4}  {'AGE':>5}  NOTE"
    out.append(_c(hdr, "1", color))
    seen = set()
    for h in rep["hosts"]:
        seen.add(h["hostname"])
        lr = last.get(h["hostname"], {})
        st = h["status"]
        hs = mon.hosts.get(h["hostname"])
        if st == "UNKNOWN" and hs is not None and len(hs.buckets) < 10:
            note = f"warming up {len(hs.buckets)}/10 min of history"
        else:
            note = (h["top_cause"] or "") if st in ("WARNING", "SHUTDOWN") and h["top_cause"] else ""
            if h["reasons"] and st != "HEALTHY":
                note = (note + " | " if note else "") + h["reasons"][0]
        age = f"{int(time.time() - lr['_rx'])}s" if lr.get("_rx") else "-"
        row = (f"{h['hostname'][:15]:<16}{_c(f'{st:<10}', COL[st], color)}"
               f"{_fmt(h['risk_score'], 3):>6}  {_fmt(lr.get('core')):>6}{_fmt(lr.get('mem')):>7}"
               f"{_fmt(lr.get('power')):>7}  {lr.get('xid') or '-':>4}  {age:>5}  {note}")
        out.append(row)
    for name, msg in feed.notes.items():
        if name not in seen:
            out.append(f"{name[:15]:<16}" + _c("NO DATA   ", "90", color) + f"        {msg}")
    out += ["", f"report -> {report_path}   |   Ctrl+C to quit"]
    if not color:
        out = [ln[:width] for ln in out]
    return "\n".join(out)


def _summarise(r: dict) -> dict:
    mx = lambda v: max([x for x in (v or []) if x is not None], default=None)
    sm = lambda v: sum(x for x in (v or []) if x is not None) if v else None
    return {"core": mx(r.get("gpu_core_temp")), "mem": mx(r.get("gpu_mem_temp")),
            "power": sm(r.get("gpu_power")), "xid": r.get("xid"), "_rx": time.time()}


# ------------------------------------------------------------------ commands
def cmd_watch(a):
    from . import config as C
    from .monitor import FleetMonitor
    from .predictor import FailurePredictor

    if not Path(a.model).exists():
        sys.exit(f"No model at {a.model}.  Train one first:  python -m src.workflow train ...\n"
                 "(or  python -m src.workflow demo-data && python -m src.workflow train --data data/demo/telemetry_demo.parquet)")
    pred = FailurePredictor.load(a.model)
    mon = FleetMonitor(pred)
    u = pred.b.get("usable")
    usable = u.get(pred.pick_horizon(mon.horizon)) if isinstance(u, dict) else u
    C.REPLAY_MODE = bool(a.demo)
    feed, stop = Feed(), threading.Event()
    sm = SourceManager(feed, Path(a.servers))
    if a.demo:
        threading.Thread(target=_src_demo, args=(a.demo_servers, feed, stop), daemon=True).start()
    if a.stdin:
        threading.Thread(target=_src_stdin, args=(feed, stop), daemon=True).start()
    if not a.demo and not a.stdin and not load_servers(Path(a.servers)):
        print(f"No servers registered yet ({a.servers}).\n"
              "  nocktal server add gpu01 --ssh user@10.0.0.5\n"
              "  nocktal server add this-pc --local\n"
              "  nocktal watch --demo        (simulated servers)\n"
              "Watching anyway: servers you add now will appear automatically.\n")
        time.sleep(1.5)

    color = not a.plain and not a.json and sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    if color and os.name == "nt":
        os.system("")                                   # enable ANSI on Windows 10+
    last: dict[str, dict] = {}
    t_end = time.time() + a.duration if a.duration else None
    next_json = 0.0
    try:
        while t_end is None or time.time() < t_end:
            sm.poll()
            batch: dict[str, list] = {}
            while True:
                try:
                    h, r = feed.q.get_nowait()
                except queue.Empty:
                    break
                batch.setdefault(h, []).append(r)
                last[h] = _summarise(r)
            for h, rs in batch.items():
                try:
                    mon.ingest(h, rs)
                except Exception as e:                  # a bad reading must never kill the monitor
                    feed.notes[h] = f"bad data: {str(e)[:60]}"
            rep = mon.fleet()
            if batch or not REPORT_FILE.exists():
                mon.write_report(a.report)
            if a.json:
                if time.time() >= next_json:
                    print(json.dumps(rep, default=str), flush=True)
                    next_json = time.time() + a.refresh
            else:
                width = shutil.get_terminal_size((120, 30)).columns
                frame = render(rep, last, mon, feed, usable, color, width, a.report)
                sys.stdout.write(("\033[H\033[J" if color else "\n") + frame + "\n")
                sys.stdout.flush()
            time.sleep(a.refresh)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        sm.stop()


def cmd_server(a):
    path = Path(a.servers)
    servers = load_servers(path) or []
    if a.action == "list":
        if not servers:
            print("No servers registered. Add one:  nocktal server add gpu01 --ssh user@host")
        for s in servers:
            where = s.get("target") or s.get("path") or "this machine"
            print(f"{s['name']:<16}{s['type']:<8}{where}  (every {s.get('interval', 10)}s)")
        return
    if a.action == "remove":
        n = [s for s in servers if s["name"] != a.name]
        if len(n) == len(servers):
            sys.exit(f"No server named {a.name!r}")
        save_servers(n, path)
        print(f"Removed {a.name}")
        return
    if a.action == "add":
        if a.ssh:
            spec = {"name": a.name, "type": "ssh", "target": a.ssh}
            if a.port:
                spec["port"] = a.port
            if a.key:
                spec["key"] = a.key
        elif a.file:
            spec = {"name": a.name, "type": "file", "path": a.file}
        elif a.local:
            spec = {"name": a.name, "type": "local"}
        else:
            sys.exit("Say how to reach it:  --ssh user@host   |   --file feed.jsonl   |   --local")
        spec["interval"] = a.interval
        servers = [s for s in servers if s["name"] != a.name] + [spec]
        save_servers(servers, path)
        print(f"Added {a.name} ({spec['type']}). A running `nocktal watch` picks it up within ~2 s.")
        if a.ssh:
            print("Check it works:  nocktal server test", a.name)
        return
    if a.action == "test":
        spec = next((s for s in servers if s["name"] == a.name), None)
        if not spec:
            sys.exit(f"No server named {a.name!r}")
        from . import agent
        feed, stop = Feed(), threading.Event()
        fn = {"ssh": _src_ssh, "local": _src_local, "file": _src_file}[spec["type"]]
        threading.Thread(target=fn, args=(spec, feed, stop), daemon=True).start()
        end = time.time() + 25
        while time.time() < end:
            try:
                h, r = feed.q.get(timeout=1)
                stop.set()
                print("OK - got a reading:\n" + json.dumps(r, indent=1))
                return
            except queue.Empty:
                pass
        stop.set()
        print("FAILED -", feed.notes.get(a.name, "no data within 25 s"))
        sys.exit(1)


def cmd_status(a):
    try:
        rep = json.loads(Path(a.report).read_text())
    except FileNotFoundError:
        sys.exit(f"No report yet at {a.report}. Run `nocktal watch` first.")
    if a.json:
        print(json.dumps(rep, indent=1))
        return
    print(f"{rep['generated_at']}  servers={rep['total_hosts']}  {rep['counts']}")
    for h in rep["hosts"]:
        print(f"  {h['hostname']:<16}{h['status']:<10}risk={h['risk_score']}  {(h['reasons'] or [''])[0]}")


def cmd_agent(a):
    from . import agent
    argv = ["--interval", str(a.interval), "--count", str(a.count)]
    if a.hostname:
        argv += ["--hostname", a.hostname]
    if a.out:
        argv += ["--out", a.out]
    if a.xid:
        argv += ["--xid"]
    agent.main(argv)


def main(argv=None):
    from . import config as C
    ap = argparse.ArgumentParser(prog="nocktal", description="Live GPU-server health monitor and failure predictor.")
    ap.add_argument("--version", action="version", version=f"nocktal {VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    w = sub.add_parser("watch", help="live dashboard of all servers (also writes the GUI report file)")
    w.add_argument("--demo", action="store_true", help="simulate servers (no hardware needed)")
    w.add_argument("--demo-servers", type=int, default=6)
    w.add_argument("--stdin", action="store_true", help="read JSON lines from stdin")
    w.add_argument("--servers", default=str(SERVERS_FILE))
    w.add_argument("--model", default=str(C.MODEL_PATH))
    w.add_argument("--report", default=str(REPORT_FILE))
    w.add_argument("--refresh", type=float, default=2.0, help="screen/report refresh in seconds")
    w.add_argument("--plain", action="store_true", help="no colours / no screen clearing (logs)")
    w.add_argument("--json", action="store_true", help="print the full fleet JSON every refresh instead of a table")
    w.add_argument("--duration", type=float, default=0, help="exit after N seconds (testing)")
    w.set_defaults(fn=cmd_watch)

    s = sub.add_parser("server", help="manage the monitored servers")
    s.add_argument("action", choices=["add", "list", "remove", "test"])
    s.add_argument("name", nargs="?")
    s.add_argument("--ssh", help="user@host: agentless, runs nvidia-smi over SSH (key login required)")
    s.add_argument("--port", type=int)
    s.add_argument("--key", help="SSH private key file")
    s.add_argument("--file", help="JSON-lines file/glob written by `nocktal agent --out`")
    s.add_argument("--local", action="store_true", help="this machine (needs nvidia-smi)")
    s.add_argument("--interval", type=int, default=10, help="seconds between samples")
    s.add_argument("--servers", default=str(SERVERS_FILE))
    s.set_defaults(fn=cmd_server)

    t = sub.add_parser("status", help="print the last fleet report once")
    t.add_argument("--report", default=str(REPORT_FILE))
    t.add_argument("--json", action="store_true")
    t.set_defaults(fn=cmd_status)

    g = sub.add_parser("agent", help="run ON a server: print telemetry as JSON lines")
    g.add_argument("--interval", type=float, default=10)
    g.add_argument("--hostname")
    g.add_argument("--out")
    g.add_argument("--xid", action="store_true")
    g.add_argument("--count", type=int, default=0)
    g.set_defaults(fn=cmd_agent)

    a = ap.parse_args(argv)
    if a.cmd == "server" and a.action in ("add", "remove", "test") and not a.name:
        ap.error(f"`server {a.action}` needs a server name")
    a.fn(a)


if __name__ == "__main__":
    main()
