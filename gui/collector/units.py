"""Central unit registry and normalizer for the 37 LMID channels.

Two separate questions are tracked for every channel and never mixed up:

1. SOURCE -> CANONICAL: what unit does the collector produce and what internal unit do we store?
   This conversion is exact physics (kB -> bytes is a fixed factor) and is applied by the normalizer. The canonical
   unit is deliberately the plain SI/base unit (bytes, bytes/s, ms, percent, W, C): it makes no guess about LMID.
2. CANONICAL -> LMID MODEL INPUT: what unit were the LMID training files in?
   The Alibaba dataset does not document this. `lmid_verified` is False for every channel unless the unit
   was established from documentation or from the training files themselves. When it is not verified the
   normalizer applies NO model-side conversion and reports the channel as unit-unverified.

`lmid_unit` is the best *hypothesis* and is only ever used for reporting, never to rescale values.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

LMID_CHANNELS = [
    "cpu_load1", "cpu_load5", "cpu_load15", "nic_down_cnt", "runq", "cpu_not_idle", "cpu_iowait", "cpu_system",
    "cpu_user", "cpu_steal", "cpu_nice", "mem_free", "mem_available_rate", "mem_swap_cached", "mem_swap_free",
    "mem_active", "mem_writeback", "mem_slab_size", "mem_sunreclaim", "mem_hardware_corrupted",
    "mem_hugepages_free", "mem_hugepages_rsvd", "disk_util", "disk_bps", "disk_iops", "disk_await", "disk_qu",
    "disk_rq", "disk_svctm", "hardware_cpu_power", "hardware_mem_power", "hardware_psu_power",
    "hardware_total_power", "hardware_cpu1_temp", "hardware_cpu2_temp", "hardware_mem1_temp", "hardware_mem2_temp",
]

# Conversion factors from a *source* unit to the canonical unit. Only entries listed here are known conversions.
# Everything else is "unknown" and is refused (never guessed).
_FACTORS = {
    ("B", "B"): 1.0, ("KiB", "B"): 1024.0, ("MiB", "B"): 1024.0 ** 2, ("GiB", "B"): 1024.0 ** 3,
    ("kB", "B"): 1024.0,  # /proc/meminfo "kB" is KiB (kernel docs)
    ("B", "GiB"): 1 / 1024.0 ** 3, ("KiB", "GiB"): 1 / 1024.0 ** 2, ("MiB", "GiB"): 1 / 1024.0, ("GiB", "GiB"): 1.0,
    ("kB", "GiB"): 1 / 1024.0 ** 2,
    ("B/s", "B/s"): 1.0, ("KiB/s", "B/s"): 1024.0, ("MiB/s", "B/s"): 1024.0 ** 2,
    ("s", "s"): 1.0, ("ms", "s"): 1e-3, ("us", "s"): 1e-6,
    ("s", "ms"): 1e3, ("ms", "ms"): 1.0, ("us", "ms"): 1e-3,
    ("percent", "percent"): 1.0, ("fraction", "percent"): 100.0, ("fraction", "fraction"): 1.0,
    ("percent", "fraction"): 0.01,
    ("W", "W"): 1.0, ("mW", "W"): 1e-3, ("uW", "W"): 1e-6,
    ("C", "C"): 1.0, ("mC", "C"): 1e-3,
    ("count", "count"): 1.0, ("ops/s", "ops/s"): 1.0, ("pages", "pages"): 1.0,
    ("ratio", "ratio"): 1.0, ("load", "load"): 1.0,
    ("sectors", "sectors"): 1.0, ("B", "sectors"): 1 / 512.0,  # 1 sector = 512 bytes (Linux block layer)
}
_OFFSETS = {("F", "C"): (5 / 9, -32 * 5 / 9), ("K", "C"): (1.0, -273.15), ("C", "C"): (1.0, 0.0)}


def convert_scalar(value: float, src: str, dst: str) -> Optional[float]:
    """Convert between two *known* units. Returns None when the pair is not in the table (no guessing)."""
    if (src, dst) in _OFFSETS:
        k, b = _OFFSETS[(src, dst)]
        return value * k + b
    f = _FACTORS.get((src, dst))
    return None if f is None else value * f


@dataclass(frozen=True)
class UnitSpec:
    channel: str
    source_unit: str            # what collectors emit (the "raw" unit)
    canonical_unit: str         # what Nocktal stores internally
    lmid_unit: Optional[str]    # hypothesis for LMID training unit (None = no hypothesis)
    lmid_verified: bool         # True only when established from docs or training data
    min_plausible: float        # hard physical lower bound (values below are INVALID, not clipped)
    max_plausible: Optional[float]  # hard physical upper bound (None = unbounded)
    typical_range: str          # human readable, where known
    evidence: str
    meaning: str = ""

    def model_conversion(self) -> Optional[tuple]:
        """(factor, offset) from canonical to LMID input unit, only when that unit is verified."""
        if not self.lmid_verified or self.lmid_unit is None:
            return None
        if self.canonical_unit == self.lmid_unit:
            return (1.0, 0.0)
        if (self.canonical_unit, self.lmid_unit) in _OFFSETS:
            return _OFFSETS[(self.canonical_unit, self.lmid_unit)]
        f = _FACTORS.get((self.canonical_unit, self.lmid_unit))
        return None if f is None else (f, 0.0)


_NOEVID = ("No LMID documentation or training shard was available when this registry was written. "
           "Unit hypothesis only; run `agent.py --compare` against LMID shards to gather evidence.")


def _u(ch, src, canon, lmid, lo, hi, rng, ev=_NOEVID, meaning=""):
    return UnitSpec(ch, src, canon, lmid, False, lo, hi, rng, ev, meaning)


_SPECS = [
    _u("cpu_load1", "load", "load", "load", 0, None, "0 .. several x core count", meaning="1-min run-queue load average"),
    _u("cpu_load5", "load", "load", "load", 0, None, "0 .. several x core count", meaning="5-min load average"),
    _u("cpu_load15", "load", "load", "load", 0, None, "0 .. several x core count", meaning="15-min load average"),
    _u("runq", "count", "count", "count", 0, None, "0 .. hundreds", meaning="runnable tasks (procs_running)"),
    _u("cpu_not_idle", "percent", "percent", "percent", 0, 100, "0..100", meaning="100 - idle, percent of all CPUs"),
    _u("cpu_iowait", "percent", "percent", "percent", 0, 100, "0..100"),
    _u("cpu_system", "percent", "percent", "percent", 0, 100, "0..100"),
    _u("cpu_user", "percent", "percent", "percent", 0, 100, "0..100"),
    _u("cpu_steal", "percent", "percent", "percent", 0, 100, "0..100"),
    _u("cpu_nice", "percent", "percent", "percent", 0, 100, "0..100"),
    _u("nic_down_cnt", "count", "count", "count", 0, None, "0 normally", meaning="NIC link-down events in the interval"),
    _u("mem_free", "B", "B", None, 0, None, "0 .. host RAM",
       "Model split points on mem_free are around 0.6-2.0, which suggests GiB-like magnitude, but this is "
       "only inference from the model file, not verification.", "MemFree"),
    _u("mem_available_rate", "fraction", "fraction", None, 0, 1, "0..1",
       "Model split points are 0.01-0.21, consistent with a fraction; also could be a percent/100. Unverified."),
    _u("mem_swap_cached", "B", "B", None, 0, None, "0 .. swap size"),
    _u("mem_swap_free", "B", "B", None, 0, None, "0 .. swap size",
       "Simulator template values (~5100) and a single model split at 5113.7 suggest MiB, which conflicts with "
       "the GiB scale of mem_free. Unit of this channel is genuinely ambiguous. Unverified."),
    _u("mem_active", "B", "B", None, 0, None, "0 .. host RAM"),
    _u("mem_writeback", "B", "B", None, 0, None, "0 .. small"),
    _u("mem_slab_size", "B", "B", None, 0, None, "0 .. host RAM"),
    _u("mem_sunreclaim", "B", "B", None, 0, None, "0 .. host RAM"),
    _u("mem_hardware_corrupted", "B", "B", None, 0, None, "0 normally"),
    _u("mem_hugepages_free", "pages", "pages", None, 0, None, "0 .. many", meaning="HugePages_Free (page count)"),
    _u("mem_hugepages_rsvd", "pages", "pages", None, 0, None, "0 .. many", meaning="HugePages_Rsvd (page count)"),
    _u("disk_util", "percent", "percent", None, 0, 110, "0..100 (small overshoot tolerated: sampling jitter)",
       "Model splits are 0.1-0.45, which fits a fraction OR a low percent. Ambiguous. Unverified."),
    _u("disk_bps", "B/s", "B/s", None, 0, None, "0 .. device limit",
       "Model splits 0.3-0.75 do not look like bytes/s; the training unit may be MB/s or GB/s. Unverified."),
    _u("disk_iops", "ops/s", "ops/s", "ops/s", 0, None, "0 .. 1e6"),
    _u("disk_await", "ms", "ms", "ms", 0, None, "0 .. thousands"),
    _u("disk_qu", "count", "count", None, 0, None, "0 .. hundreds", meaning="average queue length (iostat avgqu-sz)"),
    _u("disk_rq", "sectors", "sectors", None, 0, None, "1 .. few hundred",
       "Name pattern (util/await/svctm/qu/rq) matches the classic `iostat -x` columns; disk_rq is read as avgrq-sz "
       "(512-byte sectors). Simulator values (75-114) fit. Hypothesis only.", "average request size (iostat avgrq-sz)"),
    _u("disk_svctm", "ms", "ms", "ms", 0, None, "0 .. thousands"),
    _u("hardware_cpu_power", "W", "W", "W", 0, 5000, "0 .. ~1000"),
    _u("hardware_mem_power", "W", "W", "W", 0, 5000, "0 .. ~500"),
    _u("hardware_psu_power", "W", "W", "W", 0, 20000, "0 .. ~3000"),
    _u("hardware_total_power", "W", "W", "W", 0, 20000, "0 .. ~3000"),
    _u("hardware_cpu1_temp", "C", "C", "C", -40, 150, "20 .. 100"),
    _u("hardware_cpu2_temp", "C", "C", "C", -40, 150, "20 .. 100"),
    _u("hardware_mem1_temp", "C", "C", "C", -40, 150, "20 .. 100"),
    _u("hardware_mem2_temp", "C", "C", "C", -40, 150, "20 .. 100"),
]
REGISTRY: dict[str, UnitSpec] = {s.channel: s for s in _SPECS}
assert list(REGISTRY) == LMID_CHANNELS or set(REGISTRY) == set(LMID_CHANNELS)
assert len(REGISTRY) == 37


@dataclass
class Normalized:
    channel: str
    raw: Optional[float]
    value: Optional[float]          # canonical-unit value (None when missing/invalid)
    source_unit: Optional[str]
    canonical_unit: str
    conversion: str                 # human description, "none" when nothing was applied
    status: str                     # ok | missing | invalid | impossible | unknown_unit
    note: str = ""
    lmid_verified: bool = False
    model_value: Optional[float] = None  # value in verified LMID unit, only when lmid_verified


class UnitNormalizer:
    """Converts raw collector readings to the canonical unit exactly once.

    Double conversion is prevented structurally: collectors hand over `Reading(raw, unit)` and the normalizer
    refuses a reading that is already tagged as normalized (`already_normalized=True`).
    """

    def __init__(self, registry: dict[str, UnitSpec] | None = None):
        self.registry = registry or REGISTRY

    def normalize(self, channel: str, raw, source_unit: Optional[str], already_normalized: bool = False) -> Normalized:
        spec = self.registry.get(channel)
        if spec is None:
            return Normalized(channel, None, None, source_unit, "?", "none", "unknown_unit", "channel is not an LMID channel")
        base = dict(channel=channel, source_unit=source_unit, canonical_unit=spec.canonical_unit, lmid_verified=spec.lmid_verified)
        if raw is None:
            return Normalized(raw=None, value=None, conversion="none", status="missing", note="no reading", **base)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            try:
                raw = float(raw)
            except (TypeError, ValueError):
                return Normalized(raw=None, value=None, conversion="none", status="invalid", note=f"non-numeric value {raw!r}", **base)
        raw = float(raw)
        if not math.isfinite(raw):
            return Normalized(raw=None, value=None, conversion="none", status="invalid", note="NaN or infinite", **base)
        if already_normalized:
            # Idempotence: a value that has already been through the normalizer is only range-checked.
            return self._check(spec, raw, raw, "none (already normalized)", base)
        if source_unit is None:
            return Normalized(raw=raw, value=None, conversion="none", status="unknown_unit", note="source unit unknown, value not converted", **base)
        v = convert_scalar(raw, source_unit, spec.canonical_unit)
        if v is None:
            return Normalized(raw=raw, value=None, conversion="none", status="unknown_unit",
                              note=f"no known conversion {source_unit} -> {spec.canonical_unit}", **base)
        conv = "none" if source_unit == spec.canonical_unit else f"{source_unit} -> {spec.canonical_unit}"
        return self._check(spec, raw, v, conv, base)

    def _check(self, spec: UnitSpec, raw: float, v: float, conv: str, base: dict) -> Normalized:
        # Tolerance for float rounding on fraction/percent bounds only; real excursions are rejected, never clipped.
        tol = 1e-6 * max(1.0, abs(spec.max_plausible or 1.0))
        if v < spec.min_plausible - tol or (spec.max_plausible is not None and v > spec.max_plausible + tol):
            return Normalized(raw=raw, value=None, conversion=conv, status="impossible",
                              note=f"{v:.6g} {spec.canonical_unit} outside physical range [{spec.min_plausible}, {spec.max_plausible}]", **base)
        mv = None
        mc = spec.model_conversion()
        if mc is not None:
            mv = v * mc[0] + mc[1]
        return Normalized(raw=raw, value=v, conversion=conv, status="ok", model_value=mv, **base)
