"""Synthetic LMID telemetry with overlapping, ramped fault schedules.

The simulator generates raw measurements only. Every sample is sent to the main
fleet service, where the supplied LMID model performs the actual inference.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import numpy as np

R = json.loads((Path(__file__).parent / "recipes.json").read_text(encoding="utf-8"))
SENSORS = list(R["templates"][0]["levels"].keys())
POINTS = 96
STEP_MIN = 15
FAULT_KINDS = list(R["faults"].keys())
EASE = 1.6


@dataclass
class Window:
    id: str
    kind: str
    start_day: int
    start_hour: int
    end_day: int
    end_hour: int
    peak: float = 1.0
    ramp_hours: int = 6
    shutdown_after: bool = False
    ramp_out_hours: int | None = None

    def span(self) -> tuple[float, float]:
        return ((self.start_day - 1) * 24 + self.start_hour,
                (self.end_day - 1) * 24 + self.end_hour)

    def intensity(self, h: float) -> float:
        """Triangular/trapezoidal fault envelope with configurable recovery ramp."""
        start, end = self.span()
        if h < start or h >= end:
            return 0.0
        ramp_in = max(0.25, float(self.ramp_hours))
        rising = min(1.0, max(0.0, (h - start) / ramp_in))
        ramp_out_value = 0.0 if self.shutdown_after else self.ramp_out_hours
        if ramp_out_value is None:
            ramp_out_value = self.ramp_hours
        falling = 1.0
        if ramp_out_value and ramp_out_value > 0:
            falling = min(1.0, max(0.0, (end - h) / float(ramp_out_value)))
        return float(self.peak * min(rising, falling))

    def ends_between(self, previous_h: float, current_h: float) -> bool:
        _, end = self.span()
        return self.shutdown_after and previous_h < end <= current_h


class SimServer:
    def __init__(self, hostname: str, start: datetime, seed: int | None = None):
        stable_seed = int(hashlib.sha1(hostname.encode()).hexdigest()[:8], 16)
        self.hostname = hostname
        self.rng = np.random.default_rng(stable_seed if seed is None else seed)
        template = R["templates"][stable_seed % len(R["templates"])]
        jitter = lambda: float(np.exp(self.rng.normal(0, 0.05)))
        self.base = {sensor: value * jitter() for sensor, value in template["levels"].items()}
        self.base_counts = {key: max(1, int(value * jitter())) for key, value in template["counts"].items()}
        self.start = start
        self.t_h = 0.0
        self.windows: list[Window] = []
        self.buf = {sensor: [] for sensor in SENSORS}
        self.hist_i: list[tuple[float, float, str]] = []
        self.down = False
        self.shutdown_at: str | None = None
        self.shutdown_window_id: str | None = None
        for index in range(POINTS):
            self._append_point(-(POINTS - index) * STEP_MIN / 60.0, [])

    def now(self) -> datetime:
        return self.start + timedelta(hours=self.t_h)

    def active(self, h: float) -> list[tuple[Window, float]]:
        return [(window, intensity) for window in self.windows
                if (intensity := window.intensity(h)) > 0]

    def _append_point(self, h: float, active: Iterable[tuple[Window, float]]):
        active = list(active)
        intensities = [(window.kind, intensity ** EASE) for window, intensity in active]
        for kind, eased in intensities:
            self.hist_i.append((h, eased, kind))
        for sensor in SENSORS:
            level = self.base[sensor]
            for window, intensity in active:
                fault = R["faults"][window.kind]
                factor = fault.get("fac", {}).get(sensor)
                if factor is not None:
                    level *= float(factor) ** (intensity ** EASE)
            diurnal = 0.05 * abs(level) * np.sin(2 * np.pi * (h % 24) / 24)
            value = level + diurnal + self.rng.normal(0, 0.03 * abs(level) + 1e-3)
            nic_intensity = max((i for w, i in active if R["faults"][w.kind].get("nic")), default=0.0)
            if sensor == "nic_down_cnt" and nic_intensity:
                value = 1.0 if self.rng.random() < min(0.9, nic_intensity) else 0.0
            self.buf[sensor].append(float(max(0.0, value)))
            if len(self.buf[sensor]) > POINTS:
                self.buf[sensor].pop(0)
        self.hist_i = [(hour, intensity, kind) for hour, intensity, kind in self.hist_i if h - hour <= 24.0]

    def advance(self, hours: float):
        """Advance at 15-minute resolution and stop at a scheduled simulated shutdown."""
        if self.down:
            raise RuntimeError("The simulated server is shut down. Reset it before advancing.")
        if hours <= 0:
            raise ValueError("Advance duration must be positive.")
        steps = max(1, int(round(hours * 60 / STEP_MIN)))
        for _ in range(steps):
            previous = self.t_h
            self.t_h += STEP_MIN / 60.0
            due_windows = [window for window in self.windows if window.ends_between(previous, self.t_h)]
            active = self.active(self.t_h)
            if due_windows:
                pre_end_h = max(0.0, self.t_h - 1e-9)
                active_ids = {window.id for window, _ in active}
                for window in due_windows:
                    if window.id not in active_ids:
                        intensity = window.intensity(pre_end_h)
                        if intensity > 0:
                            active.append((window, intensity))
            self._append_point(self.t_h, active)
            if due_windows:
                self.down = True
                self.shutdown_at = self.now().isoformat(timespec="seconds")
                self.shutdown_window_id = due_windows[0].id
                break

    def outage_due(self) -> Window | None:
        if not self.down or not self.shutdown_window_id:
            return None
        return next((window for window in self.windows if window.id == self.shutdown_window_id), None)

    def sample(self) -> dict:
        """Return complete rolling sensor histories plus recent synthetic fault evidence."""
        effective: dict[str, float] = {}
        for hour, intensity, kind in self.hist_i:
            age_hours = max(0.0, self.t_h - hour)
            faded = intensity * max(0.0, 1.0 - age_hours / 24.0)
            effective[kind] = max(effective.get(kind, 0.0), faded)

        counts = dict(self.base_counts)
        age_multiplier = 1.0
        for kind, intensity in effective.items():
            if intensity <= 0:
                continue
            fault = R["faults"].get(kind, {})
            for code, addition in fault.get("add", {}).items():
                counts[code] = int(counts.get(code, 0) + round(addition * intensity))
            age_multiplier *= float(fault.get("age", 1.0)) ** intensity
        ages = [100.0, 3000.0, 60000.0]
        ages = [value * age_multiplier for value in ages]

        active_now = self.active(self.t_h)
        if self.down:
            outage = self.outage_due()
            if outage is not None and not any(w.id == outage.id for w, _ in active_now):
                pre_end_intensity = outage.intensity(max(0.0, self.t_h - 1e-9))
                if pre_end_intensity > 0:
                    active_now.append((outage, pre_end_intensity))
        active_names = sorted({window.kind for window, _ in active_now})
        recent_names = sorted(kind for kind, value in effective.items() if value >= 0.02)
        current_intensity = max((i for _, i in active_now), default=0.0)
        return {
            "timestamp": self.now().isoformat(timespec="seconds"),
            "sensors": {sensor: [round(value, 4) for value in self.buf[sensor]] for sensor in SENSORS},
            "input_counts": {key: value for key, value in counts.items() if value > 0},
            "input_time_diff": [round(value, 1) for value in ages],
            "meta": {
                "simulated": True,
                "fault_intensity": round(float(current_intensity), 3),
                "fault_kind": ",".join(active_names) if active_names else "",
                "active_scenarios": active_names,
                "recent_scenarios": recent_names,
                "simulated_shutdown": self.down,
                "shutdown_at": self.shutdown_at,
            },
        }

    def preview(self) -> dict[str, float | None]:
        """Latest value for every sensor channel supplied to the model."""
        return {name: (round(self.buf[name][-1], 3) if self.buf[name] else None) for name in SENSORS}
