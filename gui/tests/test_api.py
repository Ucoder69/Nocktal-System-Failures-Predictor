from datetime import datetime, timezone

from fastapi.testclient import TestClient

import run as app_module
from sim.telemetry import SimServer


def test_register_agent_handshake_ingest_and_ui_broadcast(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(app_module, "REGISTRY_FILE", tmp_path / "servers.json")

    with TestClient(app_module.app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200

        registered = client.post("/api/servers", json={"name": "integration-node"})
        assert registered.status_code == 200
        registration = registered.json()
        assert registration["token"]
        assert registration["endpoint"] == "/ws/agent"

        with client.websocket_connect("/ws/ui") as ui:
            first = ui.receive_json()
            assert first["type"] == "snapshot"
            assert len(first["data"]["servers"]) == 1

            with client.websocket_connect("/ws/agent") as agent:
                agent.send_json({"type": "hello", "token": registration["token"], "hostname": "node-test"})
                welcome = agent.receive_json()
                assert welcome["type"] == "welcome"

                simulator = SimServer("node-test", datetime(2026, 1, 1, tzinfo=timezone.utc), seed=123)
                agent.send_json({"type": "sample", "sample": simulator.sample()})
                ack = agent.receive_json()
                assert ack["type"] == "ack"
                assert ack["accepted"] is True
                assert set(ack) == {"type", "accepted", "server_id", "timestamp"}

                server = None
                for _ in range(5):
                    pushed = ui.receive_json()
                    assert pushed["type"] == "snapshot"
                    candidate = pushed["data"]["servers"][0]
                    if candidate["score"] is not None:
                        server = candidate
                        break
                assert server is not None
                assert server["hostname"] == "node-test"
                assert server["connected"] is True
                assert server["prediction"]["horizon_hours"] == 72
                assert server["prediction"]["band"] in {"low", "watch", "elevated", "critical"}
                assert server["prediction"]["exact_eta_supported"] is False

        offline = client.get("/api/servers").json()["servers"][0]
        assert offline["connected"] is False
        assert offline["score"] is not None

        http_sample = SimServer("node-test", datetime(2026, 1, 1, tzinfo=timezone.utc), seed=321).sample()
        ingested = client.post(f"/api/ingest/{registration['token']}", json={"sample": http_sample})
        assert ingested.status_code == 200
        assert ingested.json()["accepted"] is True
        assert "score" not in ingested.json()

        detail = client.get(f"/api/servers/{registration['id']}").json()
        assert "token" not in detail

        deleted = client.delete(f"/api/servers/{registration['id']}")
        assert deleted.status_code == 200


def test_failure_prediction_explains_72_hour_risk_and_trend():
    engine = app_module.service.engine
    history = [
        {"score": 0.10}, {"score": 0.12}, {"score": 0.18}, {"score": 0.22},
        {"score": 0.35}, {"score": 0.48}, {"score": 0.57}, {"score": 0.62},
    ]
    prediction = app_module.FleetService._failure_prediction(
        0.624, engine.th, history,
        [{"cause": "CPU_LOAD_ANOMALY"}],
    )
    assert prediction["horizon_hours"] == 72
    assert prediction["band"] == "elevated"
    assert prediction["label"] == "Elevated failure risk"
    assert prediction["trend"] == "rising"
    assert prediction["top_signal"] == "CPU_LOAD_ANOMALY"
    assert prediction["exact_eta_supported"] is False


def test_simulator_scenario_reset_clears_old_model_history(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(app_module, "REGISTRY_FILE", tmp_path / "servers.json")
    with TestClient(app_module.app) as client:
        registered = client.post("/api/servers", json={"name": "sim-reset-node"}).json()
        sid = registered["id"]
        with client.websocket_connect("/ws/agent") as agent:
            agent.send_json({"type": "hello", "token": registered["token"],
                             "hostname": "sim-reset-node", "simulated": True})
            assert agent.receive_json()["type"] == "welcome"
            sim = SimServer("sim-reset-node", datetime(2026, 1, 1, tzinfo=timezone.utc), seed=876)
            agent.send_json({"type": "sample", "sample": sim.sample()})
            assert agent.receive_json()["type"] == "ack"
            assert len(app_module.service.runtime[sid]["history"]) == 1

            agent.send_json({"type": "scenario_reset", "simulated": True})
            assert agent.receive_json()["type"] == "scenario_reset_ack"
            runtime = app_module.service.runtime[sid]
            assert runtime["history"] == []
            assert runtime["sensor_history"] == []
            assert runtime["latest"] == {}
            assert runtime["connected"] is True

            agent.send_json({"type": "sample", "sample": sim.sample()})
            assert agent.receive_json()["type"] == "ack"
            assert len(runtime["history"]) == 1


def test_failure_prediction_works_when_model_has_no_critical_level():
    """A retrained model may have no SHUTDOWN threshold (precision never reached 50%). It must not crash the server."""
    th = {"watch": 0.09, "alert": 0.23, "shutdown": None}
    p = app_module.FleetService._failure_prediction(0.97, th, [{"score": 0.5}] * 4, [])
    assert p["band"] == "elevated"
    from engine.scoring import projected_hours
    assert projected_hours([(0, .1), (1, .2), (2, .3)], None, 0.23) is None


def test_sample_with_too_few_sensors_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(app_module, "REGISTRY_FILE", tmp_path / "servers.json")
    with TestClient(app_module.app) as client:
        reg = client.post("/api/servers", json={"name": "thin"}).json()
        thin = {"timestamp": "2026-01-01T00:00:00Z", "sensors": {"cpu_load1": [1, 2, 3, 4, 5, 6]}}
        r = client.post(f"/api/ingest/{reg['token']}", json=thin)
        assert r.status_code == 422 and "usable sensor channels" in r.json()["detail"]


def test_info_exposes_levels_and_optional_holdout(tmp_path):
    import json, shutil
    from engine.scoring import Engine, resolve_model_dir
    src = resolve_model_dir()
    shutil.copy(src / "lmid_bundle.joblib", tmp_path)
    shutil.copy(src / "lmid_metrics.json", tmp_path)
    info = Engine(tmp_path).info()
    assert info["levels"]["alert"]["precision"] > 0 and "holdout" not in info
    (tmp_path / "lmid_holdout_by_server.json").write_text(json.dumps({
        "roc_auc": 0.88, "roc_auc_ci90_resampling_servers": [0.84, 0.91], "n_failing_servers": 196, "pr_ratio": 22.5,
        "levels": {"watch": {"precision": .104, "recall": .599, "flagged_fraction": .06},
                   "alert": {"precision": .258, "recall": .42, "flagged_fraction": .017}, "shutdown": None}}))
    assert Engine(tmp_path).info()["holdout"]["levels"]["shutdown"] is None
