from datetime import datetime, timezone
from pathlib import Path

from engine.scoring import Engine, projected_hours
from sim.telemetry import SimServer, Window

ROOT = Path(__file__).resolve().parents[1]


def test_supplied_model_loads_and_exposes_thresholds():
    engine = Engine()
    info = engine.info()
    assert info["horizon_hours"] == 72
    assert 0.8 <= info["roc_auc"] <= 1.0
    assert info["thresholds"]["watch"] < info["thresholds"]["alert"] < info["thresholds"]["shutdown"]


def test_healthy_simulator_baseline_scores_below_watch():
    engine = Engine()
    sim = SimServer("unit-test-healthy", datetime(2026, 1, 1, tzinfo=timezone.utc), seed=123)
    result = engine.score(sim.sample())
    assert result["score"] < engine.th["watch"]
    assert result["status"] == "HEALTHY"


def test_injected_exception_storm_raises_real_model_score():
    engine = Engine()
    sim = SimServer("unit-test-fault", datetime(2026, 1, 1, tzinfo=timezone.utc), seed=123)
    sim.windows.append(Window("fault", "exception_storm", 1, 0, 3, 0, peak=1.0, ramp_hours=1))
    for _ in range(48):
        sim.advance(0.25)
    result = engine.score(sim.sample())
    assert result["score"] > engine.th["alert"]
    assert result["causes"]


def test_projected_eta_requires_rising_history():
    points = [(0.0, 0.12), (0.5, 0.18), (1.0, 0.30), (1.5, 0.50)]
    eta = projected_hours(points, target_thr=0.871845, alert_thr=0.231815)
    assert eta is not None and 0 <= eta <= 72
    assert projected_hours([(0, .2), (1, .18), (2, .17)], .871845, .231815) is None


def test_shutdown_precursor_runs_through_model_before_scheduled_power_off():
    engine = Engine()
    sim = SimServer("shuttest-shutdown_precursor", datetime(2026, 1, 1, tzinfo=timezone.utc), seed=123)
    sim.windows.append(Window("shutdown", "shutdown_precursor", 1, 0, 1, 4,
                              peak=1.0, ramp_hours=1, shutdown_after=True))
    for _ in range(15):
        sim.advance(0.25)
    before_power_off = engine.score(sim.sample())
    assert before_power_off["score"] > engine.th["alert"]
    assert before_power_off["causes"]
    sim.advance(0.25)
    assert sim.down is True
    assert sim.shutdown_at is not None


def test_fault_window_ramps_up_and_recovers():
    window = Window("ramp", "thermal_stress", 1, 0, 2, 0,
                    peak=1.0, ramp_hours=4, ramp_out_hours=6)
    assert window.intensity(2.0) == 0.5
    assert window.intensity(12.0) == 1.0
    assert window.intensity(21.0) == 0.5
    assert window.intensity(24.0) == 0.0


def test_overlapping_faults_are_combined_in_one_telemetry_sample():
    sim = SimServer("overlap-test", datetime(2026, 1, 1, tzinfo=timezone.utc), seed=321)
    sim.windows.extend([
        Window("power", "power_anomaly", 1, 0, 2, 0, peak=0.8, ramp_hours=1),
        Window("thermal", "thermal_stress", 1, 0, 2, 0, peak=0.7, ramp_hours=1),
    ])
    sim.advance(1.0)
    sample = sim.sample()
    assert set(sample["meta"]["active_scenarios"]) == {"power_anomaly", "thermal_stress"}
    assert len(sample["sensors"]["hardware_cpu1_temp"]) == 96
    assert sample["sensors"]["hardware_cpu1_temp"][-1] > 0


def test_future_window_does_not_change_telemetry_before_scheduled_start():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    future = SimServer("future-window-baseline", start, seed=777)
    control = SimServer("future-window-baseline", start, seed=777)
    future.windows.append(Window("day5", "exception_storm", 5, 0, 10, 0,
                                 peak=1.0, ramp_hours=4))

    future.advance(31.25)
    control.advance(31.25)
    future_sample = future.sample()
    control_sample = control.sample()
    assert future_sample["sensors"] == control_sample["sensors"]
    assert future_sample["input_counts"] == control_sample["input_counts"]
    assert future_sample["meta"]["active_scenarios"] == []
    assert future_sample["meta"]["recent_scenarios"] == []


def test_day5_to_day10_shutdown_keeps_fault_in_final_pre_poweroff_sample():
    engine = Engine()
    sim = SimServer("day5-day10-shutdown", datetime(2026, 1, 1, tzinfo=timezone.utc), seed=123)
    sim.windows.append(Window("day5-shutdown", "shutdown_precursor", 5, 0, 10, 0,
                              peak=1.0, ramp_hours=4, shutdown_after=True))

    sim.advance(215.75)
    precursor = sim.sample()
    assert sim.down is False
    assert "shutdown_precursor" in precursor["meta"]["active_scenarios"]
    assert engine.score(precursor)["score"] > engine.th["alert"]

    sim.advance(0.25)
    final_sample = sim.sample()
    assert sim.down is True
    assert sim.t_h == 216.0
    assert final_sample["meta"]["simulated_shutdown"] is True
    assert "shutdown_precursor" in final_sample["meta"]["active_scenarios"]
    assert final_sample["meta"]["fault_intensity"] > 0.9
    assert engine.score(final_sample)["score"] > engine.th["alert"]
