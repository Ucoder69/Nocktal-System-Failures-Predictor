"""Collector base classes and the sensor availability registry.

Availability states (never merged):
  collecting   - supported and the latest read succeeded
  unavailable  - supported, but the latest read failed (temporary: first sample, no I/O, device busy, ...)
  unsupported  - this OS / hardware / permission level does not provide the channel (reason recorded)
  unprobed     - not yet examined
A channel that is not "collecting" contributes NO value to the telemetry: no zero, no estimate.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable, NamedTuple, Optional

from .units import LMID_CHANNELS, REGISTRY

COLLECTING, UNAVAILABLE, UNSUPPORTED, UNPROBED = "collecting", "unavailable", "unsupported", "unprobed"


class Reading(NamedTuple):
    value: float
    unit: str


@dataclass
class ChannelStatus:
    channel: str
    state: str = UNPROBED
    source: str = "-"          # OS interface the value comes from
    dependency: str = "-"      # hardware or software required
    raw_unit: str = "-"
    reason: str = ""
    note: str = ""             # semantic caveat when supported

    @property
    def supported(self) -> bool:
        return self.state in (COLLECTING, UNAVAILABLE)


class SensorRegistry:
    """Per-channel availability record for one collector."""

    def __init__(self):
        self._s = {c: ChannelStatus(c, raw_unit=REGISTRY[c].source_unit) for c in LMID_CHANNELS}

    def supported(self, ch, source, dependency="-", raw_unit=None, note=""):
        s = self._s[ch]
        s.state, s.source, s.dependency, s.reason, s.note = UNAVAILABLE, source, dependency, "no reading yet", note
        if raw_unit:
            s.raw_unit = raw_unit

    def unsupported(self, ch, reason, source="-", dependency="-"):
        s = self._s[ch]
        s.state, s.reason, s.source, s.dependency = UNSUPPORTED, reason, source, dependency

    def ok(self, ch):
        s = self._s[ch]
        if s.state in (COLLECTING, UNAVAILABLE):
            s.state, s.reason = COLLECTING, ""

    def unavailable(self, ch, reason):
        s = self._s[ch]
        if s.state in (COLLECTING, UNAVAILABLE):
            s.state, s.reason = UNAVAILABLE, reason

    def get(self, ch) -> ChannelStatus:
        return self._s[ch]

    def all(self) -> list[ChannelStatus]:
        return [self._s[c] for c in LMID_CHANNELS]

    def counts(self) -> dict:
        out = {COLLECTING: 0, UNAVAILABLE: 0, UNSUPPORTED: 0, UNPROBED: 0}
        for s in self._s.values():
            out[s.state] += 1
        return out

    def report(self) -> list[dict]:
        return [asdict(s) | {"supported": s.supported, "normalized_unit": REGISTRY[s.channel].canonical_unit}
                for s in self.all()]


class BaseCollector:
    """Subclasses implement `_probe()` (declare what exists, prime counters) and `_read(out)` (fill readings)."""
    os_family = "base"
    os_label = "base"

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.registry = SensorRegistry()
        self.clock = clock
        self.sources: list[str] = []      # human-readable list of sensor sources found
        self._probed = False

    # --- helpers for subclasses -------------------------------------------------------------------------
    def put(self, out: dict, ch: str, value, unit: Optional[str] = None):
        """Record a reading. `unit` defaults to the channel's registered source unit."""
        out[ch] = Reading(value, unit or self.registry.get(ch).raw_unit)

    def fail(self, ch: str, reason: str):
        self.registry.unavailable(ch, reason)

    def mark_all_unprobed_unsupported(self, reason: str):
        for s in self.registry.all():
            if s.state == UNPROBED:
                self.registry.unsupported(s.channel, reason)

    # --- public API -------------------------------------------------------------------------------------
    def probe(self):
        if not self._probed:
            self._probe()
            self.mark_all_unprobed_unsupported(f"not provided by the {self.os_label} collector")
            self._probed = True
        return self

    def collect(self) -> dict:
        """One reading per currently available channel: {channel: Reading(value, source_unit)}."""
        self.probe()
        out: dict = {}
        self._read(out)
        for ch in list(out):
            self.registry.ok(ch)
        for s in self.registry.all():
            if s.state == COLLECTING and s.channel not in out:
                self.registry.unavailable(s.channel, "no reading in the latest sample")
        return out

    def _probe(self):  # pragma: no cover - abstract
        raise NotImplementedError

    def _read(self, out: dict):  # pragma: no cover - abstract
        raise NotImplementedError

    def describe(self) -> dict:
        return {"os_family": self.os_family, "os": self.os_label, "sources": list(self.sources)}
