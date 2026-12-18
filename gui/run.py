"""LMID Fleet Intelligence: local FastAPI server and WebSocket telemetry broker."""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from engine.scoring import MIN_SENSOR_CHANNELS, Engine, projected_hours

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
WEB_DIR = ROOT / "web"
REGISTRY_FILE = DATA_DIR / "servers.json"
OFFLINE_AFTER_SECONDS = 30
MAX_HISTORY = 720
MAX_SENSOR_HISTORY = 720


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_now() -> str:
    return utc_now().isoformat(timespec="seconds")


def safe_json(value: Any) -> Any:
    """Convert numpy values and non-finite floats into strict JSON-compatible data."""
    try:
        import numpy as np
        if isinstance(value, np.generic):
            value = value.item()
    except Exception:
        pass
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


class FleetService:
    def __init__(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        if not REGISTRY_FILE.exists():
            REGISTRY_FILE.write_text("[]", encoding="utf-8")
        try:
            registry = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
            if not isinstance(registry, list):
                registry = []
        except (json.JSONDecodeError, OSError):
            registry = []
        self.registry: dict[str, dict[str, Any]] = {s["id"]: s for s in registry if isinstance(s, dict) and s.get("id") and s.get("token")}
        self.runtime: dict[str, dict[str, Any]] = {}
        self.token_index: dict[str, str] = {s["token"]: sid for sid, s in self.registry.items()}
        self.agent_sockets: dict[str, WebSocket] = {}
        self.ui_sockets: set[WebSocket] = set()
        self.lock = asyncio.Lock()
        self.engine = Engine()
        for sid in self.registry:
            self.runtime[sid] = self._fresh_runtime()

    @staticmethod
    def _fresh_runtime() -> dict[str, Any]:
        return {
            "connected": False,
            "last_seen": None,
            "latest": None,
            "history": [],
            "sensor_history": [],
            "events": [],
        }

    def _save_registry(self) -> None:
        tmp = REGISTRY_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(list(self.registry.values()), indent=2), encoding="utf-8")
        tmp.replace(REGISTRY_FILE)

    async def register(self, name: str) -> dict[str, Any]:
        clean = " ".join((name or "").strip().split())
        if not clean:
            raise HTTPException(422, "Server name is required.")
        if len(clean) > 64:
            raise HTTPException(422, "Server name must be 64 characters or fewer.")
        sid = uuid.uuid4().hex[:12]
        token = secrets.token_urlsafe(32)
        record = {"id": sid, "name": clean, "token": token, "hostname": None, "created_at": iso_now()}
        async with self.lock:
            self.registry[sid] = record
            self.token_index[token] = sid
            self.runtime[sid] = self._fresh_runtime()
            self._save_registry()
        await self.broadcast()
        return {"id": sid, "name": clean, "token": token, "endpoint": "/ws/agent", "created_at": record["created_at"]}

    def _server_id(self, token: str) -> str | None:
        return self.token_index.get(token)

    def _history_times(self, history: list[dict[str, Any]]) -> list[tuple[float, float]]:
        points = []
        for item in history:
            try:
                dt = datetime.fromisoformat(item["timestamp"].replace("Z", "+00:00"))
                points.append((dt.timestamp() / 3600.0, float(item["score"])))
            except (ValueError, TypeError, KeyError):
                continue
        return points

    @staticmethod
    def _failure_prediction(score: float | None, thresholds: dict[str, Any], history: list[dict[str, Any]], causes: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Describe the supplied model's 72-hour failure-risk output without inventing an exact failure time."""
        if score is None:
            return None

        score = max(0.0, min(1.0, float(score)))
        watch = float(thresholds["watch"])
        alert = float(thresholds["alert"])
        critical = None if thresholds.get("shutdown") is None else float(thresholds["shutdown"])

        if critical is not None and score >= critical:
            band = "critical"
            label = "Critical failure risk"
            summary = "The model score has crossed its critical threshold for the 72-hour failure horizon. Escalate for immediate investigation; this does not confirm a physical shutdown."
            action = "Escalate and investigate the strongest contributing signals."
        elif score >= alert:
            band = "elevated"
            label = "Elevated failure risk"
            summary = "The model flags elevated server-failure risk within the next 72 hours. Investigate the strongest contributing signals and monitor the trend."
            action = "Investigate the leading signal groups and verify the host."
        elif score >= watch:
            band = "watch"
            label = "Watch-level failure signal"
            summary = "Early warning signals are present in the 72-hour model score. Review telemetry for changes and continue close monitoring."
            action = "Review the emerging signals and continue monitoring."
        else:
            band = "low"
            label = "No elevated failure signal"
            summary = "The model score is below its watch threshold for the 72-hour failure horizon. Continue routine monitoring."
            action = "Continue routine monitoring."

        values = []
        for item in history[-8:]:
            try:
                value = float(item["score"])
                if 0.0 <= value <= 1.0:
                    values.append(value)
            except (KeyError, TypeError, ValueError):
                continue

        trend = "insufficient"
        trend_label = "Collecting samples"
        delta_pp = None
        if len(values) >= 4:
            mid = len(values) // 2
            delta_pp = (sum(values[mid:]) / len(values[mid:]) - sum(values[:mid]) / len(values[:mid])) * 100.0
            if delta_pp >= 2.0:
                trend, trend_label = "rising", f"Rising (+{delta_pp:.1f} pp)"
            elif delta_pp <= -2.0:
                trend, trend_label = "falling", f"Falling ({delta_pp:.1f} pp)"
            else:
                trend, trend_label = "stable", "Stable"

        top_signal = causes[0].get("cause") if causes else None
        return {
            "horizon_hours": 72,
            "band": band,
            "label": label,
            "summary": summary,
            "action": action,
            "trend": trend,
            "trend_label": trend_label,
            "trend_delta_pp": round(delta_pp, 1) if delta_pp is not None else None,
            "trend_samples": len(values),
            "top_signal": top_signal,
            "exact_eta_supported": False,
        }

    def _make_view(self, sid: str, include_token: bool = False) -> dict[str, Any]:
        rec = self.registry[sid]
        rt = self.runtime[sid]
        socket_open = sid in self.agent_sockets
        connected = bool(rt["connected"] and (socket_open or (rt["last_seen"] and time.time() - rt["last_seen"] <= OFFLINE_AFTER_SECONDS)))
        latest = rt["latest"] or {}
        history = rt["history"]
        score = latest.get("score")
        projection = None
        projection_target = None
        prediction = None
        if score is not None:
            target = self.engine.th.get("shutdown")
            projection_target = "critical" if target is not None else "alert"
            projection = projected_hours(
                self._history_times(history),
                target if target is not None else self.engine.th["alert"],
                self.engine.th["alert"],
            )
            prediction = self._failure_prediction(
                score,
                self.engine.th,
                history,
                latest.get("causes") or [],
            )
        status = latest.get("status", "AWAITING")
        if not connected:
            connection_label = "Offline" if latest else "Awaiting connection"
        else:
            connection_label = "Connected"
        out = {
            "id": sid,
            "name": rec["name"],
            "hostname": rec.get("hostname") or "—",
            "created_at": rec["created_at"],
            "connected": connected,
            "connection_label": connection_label,
            "last_seen": rt["last_seen"],
            "status": status if latest else "AWAITING",
            "level": latest.get("level", "—"),
            "score": score,
            "percentile": latest.get("percentile"),
            "projected_hours": projection,
            "projected_target": projection_target,
            "prediction": prediction,
            "latest": latest,
            "history": history[-240:],
            "sensor_history": rt["sensor_history"][-240:],
            "events": rt["events"][-80:],
        }
        if include_token:
            out["token"] = rec["token"]
        return safe_json(out)

    def snapshot(self) -> dict[str, Any]:
        servers = [self._make_view(sid) for sid in self.registry]
        counts = {"healthy": 0, "warning": 0, "shutdown": 0, "offline": 0, "awaiting": 0, "total": len(servers)}
        for server in servers:
            if not server["connected"]:
                if server["status"] == "AWAITING":
                    counts["awaiting"] += 1
                else:
                    counts["offline"] += 1
            elif server["status"] == "HEALTHY":
                counts["healthy"] += 1
            elif server["status"] == "SHUTDOWN":
                counts["shutdown"] += 1
            else:
                counts["warning"] += 1
        return {"timestamp": iso_now(), "servers": servers, "counts": counts, "engine": self.engine.info()}

    async def broadcast(self) -> None:
        if not self.ui_sockets:
            return
        payload = self.snapshot()
        stale = []
        for ws in list(self.ui_sockets):
            try:
                await ws.send_json({"type": "snapshot", "data": payload})
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.ui_sockets.discard(ws)

    async def add_event(self, sid: str, kind: str, message: str, status: str | None = None) -> None:
        rt = self.runtime[sid]
        rt["events"].append({"timestamp": iso_now(), "kind": kind, "message": message, "status": status})
        del rt["events"][:-100]

    async def set_connection(self, sid: str, connected: bool, hostname: str | None = None) -> None:
        async with self.lock:
            rt = self.runtime[sid]
            was = rt["connected"]
            rt["connected"] = connected
            if connected:
                rt["last_seen"] = time.time()
                if hostname:
                    self.registry[sid]["hostname"] = hostname[:128]
                    self._save_registry()
                if not was:
                    await self.add_event(sid, "connection", f"{hostname or self.registry[sid].get('hostname') or 'Agent'} connected")
            elif was:
                await self.add_event(sid, "connection", "Agent disconnected")
        await self.broadcast()

    async def ingest(self, sid: str, sample: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(sample, dict) or not isinstance(sample.get("sensors"), dict) or not sample["sensors"]:
            raise HTTPException(422, "Sample must contain a non-empty sensors object.")
        try:
            result = safe_json(await asyncio.to_thread(self.engine.score, sample))
        except Exception as exc:
            raise HTTPException(422, f"Sample could not be scored ({type(exc).__name__}).") from exc
        if result.get("coverage", 0) < MIN_SENSOR_CHANNELS:
            raise HTTPException(422, f"Only {result.get('coverage', 0)} usable sensor channels were supplied; at least "
                                     f"{MIN_SENSOR_CHANNELS} (of 37, each with 5+ readings) are needed for a meaningful score.")
        host = str(sample.get("hostname") or "").strip()
        if host and not self.registry[sid].get("hostname"):
            self.registry[sid]["hostname"] = host[:128]
            self._save_registry()
        timestamp = sample.get("timestamp") or iso_now()
        try:
            dt = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            timestamp = dt.isoformat(timespec="seconds")
        except ValueError:
            timestamp = iso_now()
        rt = self.runtime[sid]
        previous_status = rt["latest"].get("status") if rt["latest"] else None
        latest = {
            "timestamp": timestamp,
            "score": result["score"],
            "status": result["status"],
            "level": result["level"],
            "percentile": result["percentile"],
            "causes": result["causes"],
            "snapshot": result["snapshot"],
            "meta": safe_json(sample.get("meta", {})),
        }
        rt["latest"] = latest
        rt["last_seen"] = time.time()
        rt["connected"] = True
        history = rt["history"]
        history.append({"timestamp": timestamp, "score": result["score"], "status": result["status"]})
        del history[:-MAX_HISTORY]
        sensor_point = {"timestamp": timestamp, **result["snapshot"]}
        rt["sensor_history"].append(sensor_point)
        del rt["sensor_history"][:-MAX_SENSOR_HISTORY]
        if previous_status != result["status"]:
            status_label = "CRITICAL RISK" if result["status"] == "SHUTDOWN" else result["status"]
            await self.add_event(sid, "status", f"Status changed to {status_label} ({result['score'] * 100:.1f}% model score)", result["status"])
        await self.broadcast()
        return {"accepted": True, "server_id": sid, "timestamp": timestamp}

    async def reset_simulated_history(self, sid: str) -> None:
        """Start a clean what-if run without deleting the registered server."""
        if sid not in self.runtime:
            raise HTTPException(404, "Server not found.")
        rt = self.runtime[sid]
        rt["latest"] = {}
        rt["history"].clear()
        rt["sensor_history"].clear()
        await self.add_event(sid, "scenario", "Simulator scenario reset; previous model history cleared.")
        await self.broadcast()

    async def remove(self, sid: str) -> None:
        async with self.lock:
            if sid not in self.registry:
                raise HTTPException(404, "Server not found.")
            socket = self.agent_sockets.pop(sid, None)
            if socket:
                with suppress(Exception):
                    await socket.close(code=1000)
            token = self.registry[sid]["token"]
            self.registry.pop(sid)
            self.token_index.pop(token, None)
            self.runtime.pop(sid, None)
            self._save_registry()
        await self.broadcast()


service: FleetService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    service = FleetService()
    app.state.service = service

    async def stale_monitor():
        while True:
            await asyncio.sleep(5)
            await service.broadcast()

    monitor = asyncio.create_task(stale_monitor())
    yield
    monitor.cancel()
    with suppress(asyncio.CancelledError):
        await monitor
    for ws in list(service.agent_sockets.values()):
        with suppress(Exception):
            await ws.close()


app = FastAPI(title="LMID Fleet Intelligence", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


def svc() -> FleetService:
    if service is None:
        raise HTTPException(503, "Service is starting.")
    return service


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
async def health():
    s = svc()
    return {"ok": True, "engine": s.engine.info(), "timestamp": iso_now()}


@app.get("/api/servers")
async def list_servers():
    return svc().snapshot()


@app.post("/api/servers")
async def add_server(body: dict[str, Any]):
    return await svc().register(str(body.get("name", "")))


@app.get("/api/servers/{server_id}")
async def get_server(server_id: str):
    s = svc()
    if server_id not in s.registry:
        raise HTTPException(404, "Server not found.")
    return s._make_view(server_id, include_token=False)


@app.delete("/api/servers/{server_id}")
async def delete_server(server_id: str):
    await svc().remove(server_id)
    return {"deleted": True, "id": server_id}


@app.post("/api/ingest/{token}")
async def ingest_http(token: str, body: dict[str, Any]):
    s = svc()
    sid = s._server_id(token)
    if not sid:
        raise HTTPException(401, "Unknown or revoked agent token.")
    sample = body.get("sample", body)
    result = await s.ingest(sid, sample)
    return result


@app.websocket("/ws/ui")
async def ui_socket(ws: WebSocket):
    await ws.accept()
    s = svc()
    s.ui_sockets.add(ws)
    try:
        await ws.send_json({"type": "snapshot", "data": s.snapshot()})
        while True:
            message = await ws.receive_text()
            if message == "ping":
                await ws.send_text("pong")
    except WebSocketDisconnect:
        pass
    finally:
        s.ui_sockets.discard(ws)


@app.websocket("/ws/agent")
async def agent_socket(ws: WebSocket):
    await ws.accept()
    s = svc()
    sid: str | None = None
    try:
        try:
            first = await asyncio.wait_for(ws.receive_json(), timeout=12)
        except asyncio.TimeoutError:
            await ws.close(code=4408, reason="Hello message timeout")
            return
        if not isinstance(first, dict) or first.get("type") != "hello":
            await ws.close(code=4400, reason="First message must be a hello message")
            return
        sid = s._server_id(str(first.get("token", "")))
        if not sid:
            await ws.close(code=4401, reason="Invalid agent token")
            return
        hostname = str(first.get("hostname", "")).strip() or "Unknown host"
        simulated_agent = bool(first.get("simulated", False))
        old = s.agent_sockets.get(sid)
        if old and old is not ws:
            with suppress(Exception):
                await old.close(code=4001, reason="Replaced by a new agent connection")
        s.agent_sockets[sid] = ws
        await s.set_connection(sid, True, hostname)
        await ws.send_json({"type": "welcome", "server_id": sid, "message": "Agent authenticated."})
        while True:
            message = await ws.receive_json()
            if not isinstance(message, dict):
                await ws.send_json({"type": "error", "message": "Expected a JSON object."})
                continue
            if message.get("type") == "ping":
                s.runtime[sid]["last_seen"] = time.time()
                await ws.send_json({"type": "pong"})
            elif message.get("type") == "scenario_reset":
                if not simulated_agent or message.get("simulated") is not True:
                    await ws.send_json({"type": "error", "message": "Scenario reset is only supported for authenticated simulator sessions."})
                    continue
                await s.reset_simulated_history(sid)
                await ws.send_json({"type": "scenario_reset_ack", "server_id": sid})
            elif message.get("type") == "sample":
                sample = message.get("sample", message)
                try:
                    result = await s.ingest(sid, sample)
                    await ws.send_json({"type": "ack", **result})
                except HTTPException as exc:
                    await ws.send_json({"type": "error", "message": str(exc.detail)})
            else:
                await ws.send_json({"type": "error", "message": "Unknown message type."})
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        with suppress(Exception):
            await ws.send_json({"type": "error", "message": f"Agent stream error: {type(exc).__name__}"})
    finally:
        if sid and s.agent_sockets.get(sid) is ws:
            s.agent_sockets.pop(sid, None)
            await s.set_connection(sid, False)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("run:app", host=os.getenv("LMID_BIND_HOST", "127.0.0.1"), port=8800, reload=False)
