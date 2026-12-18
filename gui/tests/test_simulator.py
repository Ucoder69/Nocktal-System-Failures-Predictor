import pytest
from fastapi.testclient import TestClient

import simulator as sm


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "STATE_FILE", tmp_path / "fleet.json")
    sm.fleet.nodes.clear()
    sm.fleet._loaded = True
    with TestClient(sm.app) as c:
        yield c
    sm.fleet.nodes.clear()


def add(client, name="sim-a", **extra):
    r = client.post("/api/servers", json={"hostname": name, "register": False, **extra})
    assert r.status_code == 200, r.text
    return r.json()["created"][0]


def test_add_many_servers_and_unique_names(client):
    r = client.post("/api/servers", json={"count": 5, "prefix": "rack-", "register": False})
    assert r.status_code == 200
    names = [n["hostname"] for n in r.json()["nodes"]]
    assert names == [f"rack-0{i}" for i in range(1, 6)]
    assert r.json()["summary"]["total"] == 5
    dup = client.post("/api/servers", json={"hostname": "rack-01", "register": False})
    assert dup.status_code == 409


def test_servers_have_independent_clocks_and_scenarios(client):
    a, b = add(client, "sim-a"), add(client, "sim-b")
    scheduled = client.post(f"/api/servers/{a}/schedule", json={
        "kind": "combined", "start_day": 1, "start_hour": 0, "end_day": 1, "end_hour": 12,
        "peak": 0.8, "ramp_hours": 3})
    assert scheduled.status_code == 200
    nodes = {n["id"]: n for n in scheduled.json()["nodes"]}
    assert len(nodes[a]["windows"]) == 1 and nodes[b]["windows"] == []

    stepped = client.post(f"/api/servers/{a}/clock/step").json()
    nodes = {n["id"]: n for n in stepped["nodes"]}
    assert nodes[a]["sim_hours"] == 0.25 and nodes[b]["sim_hours"] == 0

    window_id = nodes[a]["windows"][0]["id"]
    removed = client.delete(f"/api/servers/{a}/schedule/{window_id}")
    assert removed.status_code == 200
    assert {n["id"]: n for n in removed.json()["nodes"]}[a]["windows"] == []


def test_shutdown_scenario_powers_off_at_scheduled_end(client):
    a = add(client)
    client.post(f"/api/servers/{a}/schedule", json={
        "kind": "shutdown_precursor", "start_day": 1, "start_hour": 0, "end_day": 1, "end_hour": 1,
        "peak": 1.0, "ramp_hours": 1})
    for _ in range(4):
        assert client.post(f"/api/servers/{a}/clock/step").status_code == 200
    node = client.get("/api/state").json()["nodes"][0]
    assert node["simulated_shutdown"] is True and node["status"] == "down"
    assert node["sim_hours"] == 1.0
    assert client.post(f"/api/servers/{a}/clock/step").status_code == 409


def test_window_in_the_past_is_rejected_with_a_clear_message(client):
    a = add(client)
    sm.fleet.nodes[a].sim.advance(31.25)
    r = client.post(f"/api/servers/{a}/schedule", json={
        "kind": "exception_storm", "start_day": 1, "start_hour": 7, "end_day": 2, "end_hour": 7,
        "peak": 1.0, "ramp_hours": 1, "shutdown_after": True})
    assert r.status_code == 422
    assert "ends in the past" in r.json()["detail"] and "power-off" in r.json()["detail"].lower()


def test_future_window_is_upcoming(client):
    a = add(client)
    sm.fleet.nodes[a].sim.advance(31.25)
    r = client.post(f"/api/servers/{a}/schedule", json={
        "kind": "shutdown_precursor", "start_day": 5, "start_hour": 0, "end_day": 10, "end_hour": 0,
        "peak": 1.0, "ramp_hours": 4, "shutdown_after": True})
    w = r.json()["nodes"][0]["windows"][0]
    assert w["phase"] == "upcoming" and w["starts_in_hours"] == 64.75


def test_fleet_wide_schedule_and_clear(client):
    ids = [add(client, f"sim-{i}") for i in range(3)]
    body = {"kind": "thermal_stress", "start_day": 1, "start_hour": 1, "end_day": 2, "end_hour": 1,
            "peak": 0.8, "ramp_hours": 2}
    r = client.post("/api/fleet/schedule", json=body)
    assert r.status_code == 200 and r.json()["affected"] == 3
    assert all(len(n["windows"]) == 1 for n in r.json()["nodes"])
    subset = client.post("/api/fleet/schedule", json={**body, "server_ids": ids[:1]}).json()
    assert [len(n["windows"]) for n in subset["nodes"]] == [2, 1, 1]
    cleared = client.request("DELETE", "/api/fleet/schedule", json={"server_ids": ids[:1]}).json()
    assert cleared["cleared_windows"] == 2
    assert client.delete("/api/fleet/schedule").json()["cleared_windows"] == 2


def test_connect_without_token_is_refused_and_bulk_reports_failures(client):
    add(client, "sim-a")
    assert client.post(f"/api/servers/{next(iter(sm.fleet.nodes))}/connect").status_code == 422
    r = client.post("/api/fleet/connect")
    assert r.status_code == 200 and r.json()["affected"] == 0 and "sim-a" in r.json()["failures"]


def test_remove_server_and_telemetry_endpoint(client):
    a, b = add(client, "sim-a"), add(client, "sim-b")
    t = client.get(f"/api/servers/{a}/telemetry").json()
    assert len(t["channels"]) == len(sm.SENSORS) and all(len(v) == 96 for v in t["channels"].values())
    assert client.delete(f"/api/servers/{a}").json()["summary"]["total"] == 1
    assert client.get(f"/api/servers/{a}/telemetry").status_code == 404
    assert b in sm.fleet.nodes


def test_servers_produce_different_telemetry_and_settings_persist(client, tmp_path):
    a, b = add(client, "sim-a"), add(client, "sim-b")
    assert client.get(f"/api/servers/{a}/telemetry").json()["channels"] != client.get(f"/api/servers/{b}/telemetry").json()["channels"]
    client.post(f"/api/servers/{a}/config", json={"token": "tok-123", "speed": 6})
    sm.fleet.nodes.clear()
    sm.fleet._loaded = False
    sm.fleet.load()
    restored = {n.hostname: n for n in sm.fleet.nodes.values()}
    assert restored["sim-a"].token == "tok-123" and restored["sim-a"].speed == 6
