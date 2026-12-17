"""Turn model feature contributions into human-readable expected failure causes."""
from __future__ import annotations

import numpy as np

# signal -> (cause code, description)
CAUSES = {
    "core_mean": ("GPU_CORE_OVERHEAT", "GPU core overheating (cooling / airflow fault or sustained overload)"),
    "core_max": ("GPU_CORE_OVERHEAT", "GPU core overheating (cooling / airflow fault or sustained overload)"),
    "core_spread": ("GPU_THERMAL_IMBALANCE",
                    "One GPU running much hotter than its neighbours (fan / heat-sink / slot airflow fault)"),
    "mem_mean": ("GPU_MEMORY_OVERHEAT", "GPU memory (HBM) overheating - risk of memory / ECC errors"),
    "mem_max": ("GPU_MEMORY_OVERHEAT", "GPU memory (HBM) overheating - risk of memory / ECC errors"),
    "core_mem_gap": ("CORE_MEMORY_TEMP_GAP", "Memory temperature diverging from core temperature"),
    "gpu_power_mean": ("GPU_POWER_ANOMALY", "Abnormal GPU power draw (PSU / power-delivery instability)"),
    "gpu_power_max": ("GPU_POWER_ANOMALY", "Abnormal GPU power draw (PSU / power-delivery instability)"),
    "power_per_degree": ("COOLING_INEFFICIENCY", "Temperature rising out of proportion to power (cooling degradation)"),
    "cpu_power_mean": ("HOST_POWER_ANOMALY", "Abnormal CPU-side power draw (host / PSU issue)"),
}
SIGNAL_TEXT = {
    "core_mean": "mean GPU core temp", "core_max": "hottest GPU core temp",
    "core_spread": "GPU-to-GPU core temp spread", "mem_mean": "mean GPU memory temp",
    "mem_max": "hottest GPU memory temp", "core_mem_gap": "memory-minus-core temp gap",
    "gpu_power_mean": "mean GPU power", "gpu_power_max": "peak GPU power",
    "cpu_power_mean": "mean CPU power", "power_per_degree": "power per degree C",
}
STAT_TEXT = {"mean": "average", "std": "variability", "min": "minimum", "max": "maximum"}
WIN_TEXT = {"s": "short window", "l": "long window"}


def describe_feature(name: str) -> str:
    sig, _, rest = name.partition("__")
    base = SIGNAL_TEXT.get(sig, sig)
    if not rest:
        return f"{base} (now)"
    if rest == "trend":
        return f"{base}: short-term vs long-term trend"
    if rest == "delta_s":
        return f"{base}: change over the short window"
    stat, _, w = rest.partition("_")
    return f"{base}: {STAT_TEXT.get(stat, stat)} over {WIN_TEXT.get(w, w)}"


def explain(contrib: np.ndarray, values: np.ndarray, feature_names: list[str],
            top_causes: int = 3, evidence_per_cause: int = 2) -> list[dict]:
    """contrib: per-feature SHAP-style contributions (1-D, bias excluded) toward 'failure'."""
    groups: dict[str, dict] = {}
    for name, c, v in zip(feature_names, contrib, values):
        if c <= 0:
            continue
        sig = name.partition("__")[0]
        code, desc = CAUSES[sig]
        g = groups.setdefault(code, {"cause": code, "description": desc, "impact": 0.0, "evidence": []})
        g["impact"] += float(c)
        g["evidence"].append({"signal": describe_feature(name), "feature": name,
                              "value": None if np.isnan(v) else round(float(v), 2),
                              "impact": round(float(c), 3)})
    total = sum(g["impact"] for g in groups.values())
    if total <= 0:
        return []
    out = []
    for g in sorted(groups.values(), key=lambda g: -g["impact"])[:top_causes]:
        g["evidence"] = sorted(g["evidence"], key=lambda e: -e["impact"])[:evidence_per_cause]
        out.append({"cause": g["cause"], "description": g["description"],
                    "confidence": round(g["impact"] / total, 3), "evidence": g["evidence"]})
    return out
