"""Sensor diagnostics report (text + JSON). Needs no console connection."""
from __future__ import annotations

import json
import platform
import socket
import sys
import time
from datetime import datetime, timezone

from .base import COLLECTING, UNAVAILABLE, UNSUPPORTED
from .units import LMID_CHANNELS, REGISTRY


def consistency_warnings(vals: dict) -> list[str]:
    """Cross-channel sanity checks on one tick of normalized values."""
    w = []
    parts = [vals[c] for c in ("cpu_user", "cpu_system", "cpu_nice", "cpu_iowait", "cpu_steal") if c in vals]
    if parts and "cpu_not_idle" in vals and sum(parts) > vals["cpu_not_idle"] + 1.0:
        w.append("cpu_user+system+nice+iowait+steal exceeds cpu_not_idle by more than 1 point")
    if "hardware_total_power" in vals and "hardware_cpu_power" in vals and vals["hardware_cpu_power"] > vals["hardware_total_power"]:
        w.append("hardware_cpu_power is larger than hardware_total_power")
    if "mem_free" in vals and "mem_active" in vals and "mem_available_rate" in vals and vals["mem_available_rate"] > 1:
        w.append("mem_available_rate above 1")
    return w


def unit_status(ch: str) -> str:
    s = REGISTRY[ch]
    if s.lmid_verified:
        return f"verified: LMID input unit is {s.lmid_unit}"
    hyp = f" (hypothesis: {s.lmid_unit})" if s.lmid_unit else " (no hypothesis)"
    return "UNVERIFIED: LMID training unit not established" + hyp + "; no model-side conversion applied"


def build_report(pipeline, hostname: str | None = None) -> dict:
    col = pipeline.collector
    reg = col.registry
    channels = []
    for st in reg.all():
        spec = REGISTRY[st.channel]
        n = pipeline.last.get(st.channel)
        rej = [r for r in pipeline.rejected if r["channel"] == st.channel]
        row = {
            "channel": st.channel, "supported": st.supported, "state": st.state, "source": st.source,
            "dependency": st.dependency, "raw_unit": st.raw_unit, "normalized_unit": spec.canonical_unit,
            "lmid_unit_hypothesis": spec.lmid_unit, "lmid_unit_verified": spec.lmid_verified,
            "unit_status": unit_status(st.channel), "unit_evidence": spec.evidence,
            "reason": st.reason, "note": st.note, "meaning": spec.meaning,
            "raw_value": None if n is None else n.raw, "normalized_value": None if n is None else n.value,
            "conversion": "none" if n is None else n.conversion,
            "model_input_value": None if n is None else n.model_value,
            "readings": len(pipeline.hist.get(st.channel, [])),
            "invalid_readings": rej[-3:],
        }
        channels.append(row)
    counts = reg.counts()
    with_data = sum(1 for c in channels if c["readings"] > 0)
    verified = sum(1 for s in REGISTRY.values() if s.lmid_verified)
    vals = {c: n.value for c, n in pipeline.last.items() if n.value is not None}
    warnings = consistency_warnings(vals)
    if verified < len(LMID_CHANNELS):
        warnings.append(f"LMID unit compatibility is NOT established for {len(LMID_CHANNELS) - verified} of 37 channels; "
                        "predictions for this machine are not validated.")
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": {"hostname": hostname or socket.gethostname(), "os_family": col.os_family, "os": col.os_label,
                 "platform": platform.platform(), "machine": platform.machine(), "python": sys.version.split()[0]},
        "sensor_sources": col.sources,
        "summary": {"total_channels": len(LMID_CHANNELS), "collecting": counts[COLLECTING],
                    "temporarily_unavailable": counts[UNAVAILABLE], "unsupported": counts[UNSUPPORTED],
                    "channels_with_readings": with_data,
                    "coverage_percent": round(100.0 * counts[COLLECTING] / len(LMID_CHANNELS), 1),
                    "supported_percent": round(100.0 * (counts[COLLECTING] + counts[UNAVAILABLE]) / len(LMID_CHANNELS), 1),
                    "console_minimum_met": with_data >= 10,
                    "unit_verified_channels": verified, "unit_unverified_channels": len(LMID_CHANNELS) - verified,
                    "model_compatibility_claim": "none: units unverified; scores for real servers are not validated"},
        "channels": channels,
        "rejected_readings": pipeline.rejected[-50:],
        "warnings": warnings,
    }


def run_diagnostics(pipeline, samples: int = 3, interval: float = 2.0, hostname=None, sleep=time.sleep) -> dict:
    for _ in range(max(1, samples)):
        sleep(interval)
        pipeline.tick()
    return build_report(pipeline, hostname)


def render_text(rep: dict) -> str:
    h, s = rep["host"], rep["summary"]
    L = [f"Nocktal sensor diagnostics  ({rep['generated_at']})",
         f"Host: {h['hostname']}   OS: {h['os']}  [{h['os_family']}]   {h['machine']}   Python {h['python']}",
         "Sensor sources: " + (", ".join(rep["sensor_sources"]) or "none"), "",
         f"{'channel':<24}{'state':<13}{'raw':>13} {'unit':<9}{'normalized':>14} {'unit':<9}{'conversion':<17}unit status"]
    f = lambda v: "-" if v is None else f"{v:.6g}"
    for c in rep["channels"]:
        L.append(f"{c['channel']:<24}{c['state']:<13}{f(c['raw_value']):>13} {c['raw_unit']:<9}{f(c['normalized_value']):>14} "
                 f"{c['normalized_unit']:<9}{c['conversion']:<17}{'verified' if c['lmid_unit_verified'] else 'UNVERIFIED'}")
    L += ["", "Why channels are unsupported / unavailable:"]
    for c in rep["channels"]:
        if c["state"] in ("unsupported", "unavailable"):
            L.append(f"  - {c['channel']} [{c['state']}]: {c['reason']}")
    bad = [c for c in rep["channels"] if c["invalid_readings"]]
    if bad or rep["rejected_readings"]:
        L += ["", "Invalid or suspicious readings (rejected, not stored):"]
        for r in rep["rejected_readings"][-10:]:
            L.append(f"  - {r['channel']}: {r['status']} (raw {r['raw']}) {r['note']}")
    L += ["", f"Channels collecting now: {s['collecting']}/37   temporarily unavailable: {s['temporarily_unavailable']}   "
              f"unsupported: {s['unsupported']}",
          f"LMID channel coverage: {s['coverage_percent']}%   (console minimum of 10 channels: {'met' if s['console_minimum_met'] else 'NOT met'})",
          f"Unit verification: {s['unit_verified_channels']}/37 channels verified against LMID; "
          f"{s['unit_unverified_channels']} UNVERIFIED."]
    for w in rep["warnings"]:
        L.append(f"WARNING: {w}")
    L.append("Example (unverified channel): source reports bytes; the LMID model-input unit is not established; "
             "no model-side conversion was applied; the channel is excluded from any claim of verified unit compatibility.")
    return "\n".join(L)


def export_json(rep: dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, default=str)
