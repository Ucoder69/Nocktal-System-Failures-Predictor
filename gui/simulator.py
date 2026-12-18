"""Nocktal telemetry simulator: many simulated servers, one control panel (port 8801).

Every simulated server is a `SimNode`: its own synthetic telemetry model, its own
agent token, its own WebSocket to the fleet console and its own clock. The `Fleet`
owns the nodes, keeps them ticking, and offers bulk actions.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import urllib.error
import urllib.request
import uuid
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import websockets
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from sim.telemetry import FAULT_KINDS, SENSORS, SimServer, Window

ROOT = Path(__file__).resolve().parent
SIM_WEB = ROOT / "sim_web"
STATE_FILE = Path(os.getenv("LMID_SIM_STATE", ROOT / ".sim_fleet.json"))
DEFAULT_ADDRESS = "ws://127.0.0.1:8800/ws/agent"
SPEEDS = (0.25, 0.5, 1, 2, 6, 12, 24)
MAX_NODES = 200


def parse_start(value: str | None) -> datetime:
    if value:
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt
        except ValueError:
            pass
    return datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)


def validate_ws_address(address: str) -> str:
    address = (address or "").strip()
    if not address:
        raise HTTPException(422, "Console WebSocket address is required.")
    parsed = urlparse(address)
    if parsed.scheme not in ("ws", "wss") or not parsed.netloc:
        raise HTTPException(422, "Use a ws:// or wss:// WebSocket address.")
    return address


def console_http_base(ws_address: str) -> str:
    parsed = urlparse(ws_address)
    return f"{'https' if parsed.scheme == 'wss' else 'http'}://{parsed.netloc}"


def _console_request(method: str, url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=6) as res:  # noqa: S310 - user-chosen local console
        return json.loads(res.read() or b"{}")


async def console_call(method: str, url: str, payload: dict | None = None) -> dict:
    try:
        return await asyncio.to_thread(_console_request, method, url, payload)
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read()).get("detail")
        except Exception:
            detail = None
        raise HTTPException(502, f"The console refused the request: {detail or exc.reason}")
    except Exception as exc:
        raise HTTPException(502, f"Could not reach the fleet console at {url}: {exc}")


class SimNode:
    """One simulated server and its link to the console."""

    def __init__(self, fleet: "Fleet", node_id: str, hostname: str, *, token: str = "", gui_address: str,
                 speed: float = 1.0, start_date: datetime | None = None, console_id: str | None = None):
        self.fleet = fleet
        self.id = node_id
        self.hostname = hostname
        self.token = token
        self.gui_address = gui_address
        self.console_id = console_id
        self.speed = speed
        self.start_date = start_date or parse_start(None)
        self.playing = False
        self.connected = False
        self.connection_error: str | None = None
        self.client: websockets.ClientConnection | None = None
        self.client_task: asyncio.Task | None = None
        self.sim: SimServer | None = None
        self.last_sent: str | None = None
        self.sent_count = 0
        self.pending_ack_timestamp: str | None = None
        self.ack_event = asyncio.Event()
        self.pending_history_reset = True
        self.ensure_sim(reset=True)

    # ── simulation ──────────────────────────────────────────────────────────
    def ensure_sim(self, reset: bool = False):
        if self.sim is None or reset:
            self.sim = SimServer(self.hostname, self.start_date)
            self.last_sent = None
            self.sent_count = 0

    def schedule_view(self, window: Window) -> dict[str, Any]:
        start_h, end_h = window.span()
        now_h = self.sim.t_h
        if self.sim.down and window.id == self.sim.shutdown_window_id:
            phase, label = "powered_off", "POWERED OFF"
        elif now_h < start_h:
            phase, label = "upcoming", "UPCOMING"
        elif now_h >= end_h:
            if window.shutdown_after and not self.sim.down:
                phase, label = "missed", "MISSED · NOT POWERED OFF"
            else:
                phase, label = "completed", "COMPLETED"
        elif window.intensity(now_h) <= 0:
            phase, label = "starting", "STARTING"
        else:
            ramp_out = 0 if window.shutdown_after else (window.ramp_out_hours or 0)
            if ramp_out and end_h - now_h <= ramp_out:
                phase, label = "recovering", "RECOVERING"
            else:
                phase, label = "active", "ACTIVE"
        return {
            **window.__dict__,
            "phase": phase,
            "phase_label": label,
            "starts_in_hours": round(max(0.0, start_h - now_h), 2),
            "ends_in_hours": round(max(0.0, end_h - now_h), 2),
            "current_intensity": round(window.intensity(now_h), 3),
        }

    def status(self) -> str:
        if self.sim.down:
            return "down"
        if self.connected:
            return "playing" if self.playing else "online"
        if self.connection_error:
            return "error"
        return "offline"

    def state(self) -> dict[str, Any]:
        self.ensure_sim()
        active = sorted({w.kind for w, _ in self.sim.active(self.sim.t_h)})
        return {
            "id": self.id,
            "hostname": self.hostname,
            "token": self.token,
            "has_token": bool(self.token),
            "console_id": self.console_id,
            "gui_address": self.gui_address,
            "start_date": self.start_date.isoformat(timespec="minutes"),
            "speed": self.speed,
            "playing": self.playing,
            "connected": self.connected,
            "connection_error": self.connection_error,
            "status": self.status(),
            "sim_time": self.sim.now().isoformat(timespec="seconds"),
            "sim_hours": round(self.sim.t_h, 2),
            "windows": [self.schedule_view(w) for w in self.sim.windows],
            "active_faults": active,
            "last_sent": self.last_sent,
            "sent_count": self.sent_count,
            "simulated_shutdown": self.sim.down,
            "shutdown_at": self.sim.shutdown_at,
            "telemetry_preview": self.sim.preview(),
        }

    def telemetry(self) -> dict[str, Any]:
        self.ensure_sim()
        return {
            "id": self.id,
            "hostname": self.hostname,
            "sim_hours": round(self.sim.t_h, 2),
            "sim_time": self.sim.now().isoformat(timespec="seconds"),
            "last_sent": self.last_sent,
            "sent_count": self.sent_count,
            "connected": self.connected,
            "channels": {name: [round(v, 3) for v in self.sim.buf[name]] for name in SENSORS},
            "input_counts": {k: v for k, v in self.sim.sample()["input_counts"].items()},
        }

    # ── configuration ───────────────────────────────────────────────────────
    def configure(self, body: dict[str, Any]):
        locked = self.connected
        if "speed" in body:
            speed = float(body["speed"])
            if speed not in SPEEDS:
                raise HTTPException(422, "Unsupported speed. Choose 0.25, 0.5, 1, 2, 6, 12 or 24.")
            self.speed = speed
        wants_conn_change = any(k in body for k in ("gui_address", "token", "hostname", "start_date"))
        if wants_conn_change and locked:
            raise HTTPException(409, f"Disconnect {self.hostname} before changing its connection settings.")
        if "gui_address" in body:
            self.gui_address = validate_ws_address(str(body["gui_address"]))
        if "token" in body:
            self.token = str(body["token"]).strip()
        reset = False
        if "hostname" in body:
            name = re.sub(r"\s+", "-", str(body["hostname"]).strip())
            if not name:
                raise HTTPException(422, "Hostname cannot be empty.")
            if len(name) > 64:
                raise HTTPException(422, "Hostname must be 64 characters or fewer.")
            if name != self.hostname:
                self.fleet.assert_name_free(name, ignore=self.id)
                self.hostname = name
                reset = True
        if "start_date" in body:
            new_start = parse_start(str(body["start_date"]))
            reset = reset or new_start != self.start_date
            self.start_date = new_start
        if reset:
            self.playing = False
            self.ensure_sim(reset=True)
            self.pending_history_reset = True
        self.fleet.save()
        return self.state()

    # ── connection ──────────────────────────────────────────────────────────
    async def connect(self):
        if self.connected:
            return self.state()
        if self.sim.down:
            raise HTTPException(409, f"{self.hostname} is powered off. Reset it before reconnecting.")
        if not self.token:
            raise HTTPException(422, f"{self.hostname} has no agent token yet. Paste one, or use “Register with console”.")
        url = validate_ws_address(self.gui_address)
        self.connection_error = None
        self.client_task = asyncio.create_task(self._client_loop(url))
        for _ in range(50):
            if self.connected or self.connection_error:
                break
            await asyncio.sleep(0.1)
        if not self.connected:
            raise HTTPException(502, self.connection_error or f"{self.hostname} could not connect to the fleet console.")
        return self.state()

    async def _client_loop(self, url: str):
        try:
            async with websockets.connect(url, open_timeout=8, close_timeout=2, max_size=2**22) as ws:
                self.client = ws
                await ws.send(json.dumps({"type": "hello", "token": self.token, "hostname": self.hostname, "simulated": True}))
                response = json.loads(await asyncio.wait_for(ws.recv(), timeout=8))
                if response.get("type") != "welcome":
                    raise RuntimeError(response.get("message", "The console rejected the agent token."))
                self.connected = True
                self.connection_error = None
                await self.send_sample()
                async for message in ws:
                    try:
                        data = json.loads(message)
                        if data.get("type") == "error":
                            self.connection_error = data.get("message")
                        elif data.get("type") == "ack" and data.get("timestamp") == self.pending_ack_timestamp:
                            self.ack_event.set()
                    except Exception:
                        pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.connection_error = str(exc)[:240]
        finally:
            self.connected = False
            self.client = None

    async def disconnect(self):
        self.playing = False
        if self.client:
            with suppress(Exception):
                await self.client.close(code=1000, reason="Simulator disconnected")
        task = self.client_task
        if task and not task.done() and task is not asyncio.current_task():
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task
        self.client_task = None
        self.connected = False
        return self.state()

    async def send_sample(self, wait_for_ack: bool = False):
        if not self.client or not self.connected:
            return
        sample = self.sim.sample()
        self.last_sent = sample["timestamp"]
        self.pending_ack_timestamp = sample["timestamp"]
        self.ack_event.clear()
        try:
            if self.pending_history_reset:
                await self.client.send(json.dumps({"type": "scenario_reset", "simulated": True}))
                self.pending_history_reset = False
            await self.client.send(json.dumps({"type": "sample", "sample": sample}, separators=(",", ":")))
            self.sent_count += 1
            if wait_for_ack:
                try:
                    await asyncio.wait_for(self.ack_event.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    self.connection_error = "Final telemetry was sent, but the console's receipt did not arrive before shutdown."
        except Exception as exc:
            self.connection_error = f"Send failed: {exc}"
            self.connected = False

    async def tick(self):
        """One wall-clock second of simulated time at this node's speed."""
        if not self.playing:
            return
        try:
            self.sim.advance(self.speed)
        except RuntimeError:
            self.playing = False
            return
        if self.connected:
            await self.send_sample(wait_for_ack=self.sim.down)
        if self.sim.down:
            self.playing = False
            if self.connected:
                await self.disconnect()

    # ── clock ───────────────────────────────────────────────────────────────
    async def clock(self, action: str):
        if action == "play":
            if self.sim.down:
                raise HTTPException(409, f"{self.hostname} is powered off. Reset it before playing again.")
            self.playing = True
        elif action == "pause":
            self.playing = False
        elif action == "stop":
            self.playing = False
            self.start_date = self.sim.now()
            self.ensure_sim(reset=True)
            self.pending_history_reset = True
            if self.connected:
                await self.send_sample()
        elif action == "step":
            if self.sim.down:
                raise HTTPException(409, f"{self.hostname} is powered off. Reset it before stepping.")
            self.sim.advance(0.25)
            if self.connected:
                await self.send_sample(wait_for_ack=self.sim.down)
            if self.sim.down:
                self.playing = False
                if self.connected:
                    await self.disconnect()
        else:
            raise HTTPException(404, "Clock action must be play, pause, stop or step.")
        return self.state()

    # ── scenarios ───────────────────────────────────────────────────────────
    def add_window(self, body: dict[str, Any]) -> Window:
        kind = str(body.get("kind", ""))
        if kind not in FAULT_KINDS:
            raise HTTPException(422, f"Unknown fault kind. Choose one of: {', '.join(FAULT_KINDS)}")
        try:
            start_day = int(body.get("start_day", 1))
            start_hour = int(body.get("start_hour", 0))
            end_day = int(body.get("end_day", start_day))
            end_hour = int(body.get("end_hour", 23))
            peak = float(body.get("peak", 1.0))
            ramp_hours = int(body.get("ramp_hours", 4))
            ramp_out_hours = int(body.get("ramp_out_hours", ramp_hours))
            shutdown_after = bool(body.get("shutdown_after", False)) or kind == "shutdown_precursor"
        except (TypeError, ValueError):
            raise HTTPException(422, "Day, hour, intensity and ramp values must be numeric.")
        if not (1 <= start_day <= 365 and 1 <= end_day <= 365 and 0 <= start_hour <= 23 and 0 <= end_hour <= 23):
            raise HTTPException(422, "Use days 1–365 and hours 0–23.")
        if (end_day - 1) * 24 + end_hour <= (start_day - 1) * 24 + start_hour:
            raise HTTPException(422, "The end time must be after the start time.")
        if not 0.05 <= peak <= 1:
            raise HTTPException(422, "Intensity must be between 0.05 and 1.00.")
        if not 1 <= ramp_hours <= 72 or not 0 <= ramp_out_hours <= 72:
            raise HTTPException(422, "Ramp-in must be 1–72 hours and ramp-down 0–72 hours.")
        end_abs = (end_day - 1) * 24 + end_hour
        if end_abs <= self.sim.t_h + 1e-9:
            day = int(self.sim.t_h // 24) + 1
            elapsed = self.sim.t_h % 24
            hour = int(elapsed)
            minute = int(round((elapsed - hour) * 60))
            if minute == 60:
                hour, minute = hour + 1, 0
            raise HTTPException(
                422,
                f"This window ends in the past ({self.hostname} is at Day {day}, {hour:02d}:{minute:02d}). "
                "Reset the scenario or choose an end time after the current simulated time. "
                "A scheduled power-off only triggers when the clock crosses its end time.",
            )
        window = Window(uuid.uuid4().hex[:8], kind, start_day, start_hour, end_day, end_hour,
                        peak, ramp_hours, shutdown_after, ramp_out_hours)
        self.sim.windows.append(window)
        return window

    async def inject_now(self, body: dict[str, Any]):
        kind = str(body.get("kind", "combined"))
        if kind not in FAULT_KINDS:
            raise HTTPException(422, "Unknown fault kind.")
        if self.sim.down:
            raise HTTPException(409, f"{self.hostname} is powered off. Reset it first.")
        current = self.sim.t_h
        end_abs = current + 24
        win = Window(uuid.uuid4().hex[:8], kind, int(current // 24) + 1, int(current % 24),
                     int(end_abs // 24) + 1, int(end_abs % 24), float(body.get("peak", 1.0)), 1, False, 4)
        self.sim.windows.append(win)
        self.sim.advance(0.25)
        if self.connected:
            await self.send_sample()
        return self.state()


class Fleet:
    def __init__(self):
        self.nodes: dict[str, SimNode] = {}
        self.default_address = DEFAULT_ADDRESS
        self.clock_task: asyncio.Task | None = None
        self._loaded = False

    # persistence: names, tokens and settings only (scenarios are session-scoped)
    def save(self):
        try:
            payload = {
                "default_address": self.default_address,
                "nodes": [{"id": n.id, "hostname": n.hostname, "token": n.token, "gui_address": n.gui_address,
                           "speed": n.speed, "start_date": n.start_date.isoformat(), "console_id": n.console_id}
                          for n in self.nodes.values()],
            }
            tmp = STATE_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(STATE_FILE)
        except OSError:
            pass

    def load(self):
        if self._loaded:
            return
        self._loaded = True
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.default_address = data.get("default_address") or DEFAULT_ADDRESS
        for item in data.get("nodes", []):
            try:
                node = SimNode(self, item["id"], item["hostname"], token=item.get("token", ""),
                               gui_address=item.get("gui_address") or self.default_address,
                               speed=float(item.get("speed", 1.0)) if float(item.get("speed", 1.0)) in SPEEDS else 1.0,
                               start_date=parse_start(item.get("start_date")), console_id=item.get("console_id"))
                self.nodes[node.id] = node
            except Exception:
                continue

    def get(self, node_id: str) -> SimNode:
        node = self.nodes.get(node_id)
        if node is None:
            raise HTTPException(404, "That simulated server does not exist.")
        return node

    def assert_name_free(self, name: str, ignore: str | None = None):
        if any(n.hostname == name and n.id != ignore for n in self.nodes.values()):
            raise HTTPException(409, f"A simulated server named {name} already exists.")

    def next_names(self, prefix: str, count: int) -> list[str]:
        taken = {n.hostname for n in self.nodes.values()}
        names, i = [], 1
        while len(names) < count:
            candidate = f"{prefix}{i:02d}"
            if candidate not in taken:
                names.append(candidate)
            i += 1
        return names

    async def add(self, hostname: str, *, token: str = "", register: bool = False, gui_address: str | None = None,
                  speed: float = 1.0, start_date: datetime | None = None) -> SimNode:
        if len(self.nodes) >= MAX_NODES:
            raise HTTPException(409, f"This simulator is capped at {MAX_NODES} servers.")
        name = re.sub(r"\s+", "-", (hostname or "").strip())
        if not name:
            raise HTTPException(422, "Give the simulated server a hostname.")
        if len(name) > 64:
            raise HTTPException(422, "Hostname must be 64 characters or fewer.")
        self.assert_name_free(name)
        address = validate_ws_address(gui_address or self.default_address)
        console_id = None
        token = (token or "").strip()
        if register and not token:
            made = await console_call("POST", f"{console_http_base(address)}/api/servers", {"name": name})
            token, console_id = made.get("token", ""), made.get("id")
        node = SimNode(self, uuid.uuid4().hex[:8], name, token=token, gui_address=address,
                       speed=speed, start_date=start_date, console_id=console_id)
        self.nodes[node.id] = node
        self.save()
        return node

    async def remove(self, node_id: str, from_console: bool = False):
        node = self.get(node_id)
        await node.disconnect()
        if from_console and node.console_id:
            with suppress(HTTPException):
                await console_call("DELETE", f"{console_http_base(node.gui_address)}/api/servers/{node.console_id}")
        del self.nodes[node_id]
        self.save()

    def state(self) -> dict[str, Any]:
        nodes = [n.state() for n in self.nodes.values()]
        by = lambda s: sum(1 for n in nodes if n["status"] == s)
        return {
            "default_address": self.default_address,
            "fault_kinds": FAULT_KINDS,
            "speeds": list(SPEEDS),
            "nodes": nodes,
            "summary": {
                "total": len(nodes),
                "connected": sum(1 for n in nodes if n["connected"]),
                "playing": sum(1 for n in nodes if n["playing"]),
                "down": by("down"),
                "faulting": sum(1 for n in nodes if n["active_faults"]),
                "samples": sum(n["sent_count"] for n in nodes),
            },
        }

    async def run_clock(self):
        while True:
            await asyncio.sleep(1)
            nodes = [n for n in list(self.nodes.values()) if n.playing]
            if nodes:
                await asyncio.gather(*(n.tick() for n in nodes), return_exceptions=True)

    async def bulk(self, action: str, ids: list[str] | None = None) -> dict[str, Any]:
        targets = [self.get(i) for i in ids] if ids else list(self.nodes.values())
        failures: dict[str, str] = {}

        async def one(node: SimNode):
            try:
                if action == "connect":
                    await node.connect()
                elif action == "disconnect":
                    await node.disconnect()
                elif action in ("play", "pause", "step", "stop"):
                    if action in ("play", "step") and not node.connected:
                        raise HTTPException(409, "Not connected.")
                    await node.clock(action)
                elif action == "connect_play":
                    await node.connect()
                    await node.clock("play")
                else:
                    raise HTTPException(404, "Unknown fleet action.")
            except HTTPException as exc:
                failures[node.hostname] = str(exc.detail)

        await asyncio.gather(*(one(n) for n in targets))
        out = self.state()
        out["failures"] = failures
        out["affected"] = len(targets) - len(failures)
        return out


fleet = Fleet()


@asynccontextmanager
async def lifespan(app: FastAPI):
    fleet.load()
    fleet.clock_task = asyncio.create_task(fleet.run_clock())
    yield
    fleet.clock_task.cancel()
    with suppress(asyncio.CancelledError):
        await fleet.clock_task
    for node in list(fleet.nodes.values()):
        await node.disconnect()


app = FastAPI(title="Nocktal Simulator Fleet", version="2.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=SIM_WEB), name="static")


@app.get("/")
async def index():
    return FileResponse(SIM_WEB / "index.html")


@app.get("/api/state")
async def get_state():
    return fleet.state()


@app.post("/api/fleet/config")
async def fleet_config(body: dict[str, Any]):
    if "default_address" in body:
        fleet.default_address = validate_ws_address(str(body["default_address"]))
        fleet.save()
    return fleet.state()


@app.post("/api/servers")
async def add_server(body: dict[str, Any]):
    """Add one simulated server, or `count` of them with a shared `prefix`."""
    register = bool(body.get("register", True))
    speed = float(body.get("speed", 1.0))
    if speed not in SPEEDS:
        raise HTTPException(422, "Unsupported speed.")
    start = parse_start(body["start_date"]) if body.get("start_date") else None
    address = body.get("gui_address") or None
    count = int(body.get("count", 1) or 1)
    if not 1 <= count <= 50:
        raise HTTPException(422, "Add between 1 and 50 servers at a time.")
    created: list[SimNode] = []
    errors: dict[str, str] = {}
    if count == 1 and body.get("hostname"):
        names = [str(body["hostname"])]
    else:
        names = fleet.next_names(str(body.get("prefix") or "sim-lmid-"), count)
    for name in names:
        try:
            created.append(await fleet.add(name, token=str(body.get("token", "")) if count == 1 else "",
                                           register=register, gui_address=address, speed=speed, start_date=start))
        except HTTPException as exc:
            errors[name] = str(exc.detail)
            if count == 1:
                raise
    out = fleet.state()
    out["created"] = [n.id for n in created]
    out["errors"] = errors
    return out


@app.delete("/api/servers/{node_id}")
async def remove_server(node_id: str, console: bool = False):
    await fleet.remove(node_id, from_console=console)
    return fleet.state()


@app.post("/api/servers/{node_id}/register")
async def register_server(node_id: str):
    node = fleet.get(node_id)
    if node.connected:
        raise HTTPException(409, f"Disconnect {node.hostname} first.")
    made = await console_call("POST", f"{console_http_base(node.gui_address)}/api/servers", {"name": node.hostname})
    node.token, node.console_id = made.get("token", ""), made.get("id")
    fleet.save()
    return fleet.state()


@app.post("/api/servers/{node_id}/config")
async def configure_server(node_id: str, body: dict[str, Any]):
    fleet.get(node_id).configure(body)
    return fleet.state()


@app.post("/api/servers/{node_id}/connect")
async def connect_server(node_id: str):
    await fleet.get(node_id).connect()
    return fleet.state()


@app.post("/api/servers/{node_id}/disconnect")
async def disconnect_server(node_id: str):
    await fleet.get(node_id).disconnect()
    return fleet.state()


@app.post("/api/servers/{node_id}/clock/{action}")
async def clock_server(node_id: str, action: str):
    await fleet.get(node_id).clock(action)
    return fleet.state()


@app.get("/api/servers/{node_id}/telemetry")
async def server_telemetry(node_id: str):
    return fleet.get(node_id).telemetry()


@app.post("/api/servers/{node_id}/schedule")
async def schedule_server(node_id: str, body: dict[str, Any]):
    fleet.get(node_id).add_window(body)
    return fleet.state()


@app.delete("/api/servers/{node_id}/schedule")
async def clear_server_schedule(node_id: str):
    node = fleet.get(node_id)
    removed = len(node.sim.windows)
    node.sim.windows.clear()
    out = fleet.state()
    out["cleared_windows"] = removed
    return out


@app.delete("/api/servers/{node_id}/schedule/{window_id}")
async def remove_server_window(node_id: str, window_id: str):
    node = fleet.get(node_id)
    before = len(node.sim.windows)
    node.sim.windows = [w for w in node.sim.windows if w.id != window_id]
    if len(node.sim.windows) == before:
        raise HTTPException(404, "Schedule window not found.")
    return fleet.state()


@app.post("/api/servers/{node_id}/inject")
async def inject_server(node_id: str, body: dict[str, Any]):
    await fleet.get(node_id).inject_now(body)
    return fleet.state()


# ── fleet-wide scenario helpers: `server_ids` omitted = every server ─────────────
@app.post("/api/fleet/schedule")
async def schedule_many(body: dict[str, Any]):
    ids = body.get("server_ids")
    targets = [fleet.get(i) for i in ids] if ids else list(fleet.nodes.values())
    if not targets:
        raise HTTPException(422, "There are no simulated servers yet.")
    failures: dict[str, str] = {}
    for node in targets:
        try:
            node.add_window(body)
        except HTTPException as exc:
            failures[node.hostname] = str(exc.detail)
    if len(failures) == len(targets):
        raise HTTPException(422, next(iter(failures.values())))
    out = fleet.state()
    out["failures"] = failures
    out["affected"] = len(targets) - len(failures)
    return out


@app.post("/api/fleet/inject")
async def inject_many(body: dict[str, Any]):
    ids = body.get("server_ids")
    targets = [fleet.get(i) for i in ids] if ids else list(fleet.nodes.values())
    failures: dict[str, str] = {}
    for node in targets:
        try:
            await node.inject_now(body)
        except HTTPException as exc:
            failures[node.hostname] = str(exc.detail)
    out = fleet.state()
    out["failures"] = failures
    out["affected"] = len(targets) - len(failures)
    return out


@app.delete("/api/fleet/schedule")
async def clear_many(body: dict[str, Any] | None = None):
    ids = (body or {}).get("server_ids")
    targets = [fleet.get(i) for i in ids] if ids else list(fleet.nodes.values())
    removed = 0
    for node in targets:
        removed += len(node.sim.windows)
        node.sim.windows.clear()
    out = fleet.state()
    out["cleared_windows"] = removed
    return out


@app.post("/api/fleet/{action}")
async def fleet_action(action: str, body: dict[str, Any] | None = None):
    return await fleet.bulk(action, (body or {}).get("server_ids"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("simulator:app", host=os.getenv("LMID_BIND_HOST", "127.0.0.1"), port=8801, reload=False)
