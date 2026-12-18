"""Collector + normalizer + rolling history = the object `agent.py` runs.

Every reading passes through `UnitNormalizer` exactly once before it is stored. Missing, invalid, impossible or
unknown-unit readings are NOT stored (no zero, no clipping) and are logged for diagnostics.
"""
from __future__ import annotations

import math
from collections import deque
from datetime import datetime, timezone
from typing import Optional

from .base import BaseCollector
from .units import REGISTRY, UnitNormalizer

KEEP = 1440  # readings per channel (24 h at the default 60 s interval)


class TelemetryPipeline:
    def __init__(self, collector: BaseCollector, scale: Optional[dict] = None, keep: int = KEEP,
                 normalizer: Optional[UnitNormalizer] = None):
        self.collector = collector.probe()
        self.normalizer = normalizer or UnitNormalizer()
        self.scale = dict(scale or {})            # explicit user overrides (--scale); reported as unverified
        self.keep = keep
        self.hist: dict[str, deque] = {}
        self.last: dict = {}                      # channel -> Normalized from the latest tick
        self.rejected: list[dict] = []            # invalid / impossible / unknown-unit readings
        self.ticks = 0

    def tick(self) -> dict:
        readings = self.collector.collect()
        self.ticks += 1
        self.last = {}
        for ch, r in readings.items():
            n = self.normalizer.normalize(ch, r.value, r.unit)
            self.last[ch] = n
            if n.status != "ok":
                self.rejected.append({"tick": self.ticks, "channel": ch, "raw": n.raw, "status": n.status, "note": n.note})
                self.rejected = self.rejected[-200:]
                self.collector.registry.unavailable(ch, f"{n.status}: {n.note}")
                continue
            v = n.value * self.scale.get(ch, 1.0)
            if not math.isfinite(v):
                continue
            self.hist.setdefault(ch, deque(maxlen=self.keep)).append(float(f"{v:.10g}"))
        return self.last

    def sample(self, hostname: str) -> dict:
        """Ingestion JSON: sensors is {LMID channel: [numbers]} - the format the console already accepts."""
        return {"hostname": hostname, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "sensors": {k: list(v) for k, v in self.hist.items()}, "input_ids": "", "input_time_diff": ""}

    def ready(self, min_readings: int = 5, min_channels: int = 10) -> bool:
        """Console minimum: >= 10 channels, each with >= 5 readings. Channels with fewer readings are still sent
        (the console ignores them), so one flaky sensor never blocks the rest."""
        return sum(1 for v in self.hist.values() if len(v) >= min_readings) >= min_channels
