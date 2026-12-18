"""Nocktal telemetry collector package: OS detection, per-OS collectors, unit normalization, diagnostics."""
from __future__ import annotations

import platform

from .base import (COLLECTING, UNAVAILABLE, UNPROBED, UNSUPPORTED, BaseCollector, Reading, SensorRegistry)
from .units import LMID_CHANNELS, REGISTRY, UnitNormalizer, UnitSpec


def detect_os() -> str:
    """'windows' | 'linux' | 'macos' | 'other' (from platform.system(), which tests can mock)."""
    s = platform.system().lower()
    if s.startswith("win"):
        return "windows"
    if s == "linux":
        return "linux"
    if s == "darwin":
        return "macos"
    return "other"


class GenericCollector(BaseCollector):
    """Fallback for other OSes (BSD, ...): psutil basics only, everything else reported unsupported."""
    os_family = "other"

    def __init__(self, **kw):
        super().__init__(**kw)
        self.os_label = f"{platform.system()} {platform.release()}"

    def _probe(self):
        try:
            import psutil
        except ImportError:
            self.mark_all_unprobed_unsupported("psutil is not installed")
            return
        self._ps = psutil
        self.sources.append("psutil")
        psutil.cpu_times_percent(interval=None)
        for ch in ("cpu_user", "cpu_system", "cpu_not_idle"):
            self.registry.supported(ch, "psutil.cpu_times_percent", "psutil", "percent")
        self.registry.supported("mem_free", "psutil.virtual_memory().free", "psutil", "B")
        self.registry.supported("mem_available_rate", "psutil.virtual_memory()", "psutil", "fraction")

    def _read(self, out):
        if not hasattr(self, "_ps"):
            return
        t = self._ps.cpu_times_percent(interval=None)
        vm = self._ps.virtual_memory()
        self.put(out, "cpu_user", t.user); self.put(out, "cpu_system", t.system)
        self.put(out, "cpu_not_idle", 100.0 - t.idle)
        self.put(out, "mem_free", vm.free)
        if vm.total:
            self.put(out, "mem_available_rate", vm.available / vm.total)


def create_collector(os_name: str | None = None, **kw) -> BaseCollector:
    """Pick and probe the collector for this OS (automatic unless `os_name` is forced, e.g. in tests)."""
    os_name = os_name or detect_os()
    if os_name == "linux":
        from .linux import LinuxCollector
        c = LinuxCollector(**kw)
    elif os_name == "windows":
        from .windows import WindowsCollector
        c = WindowsCollector(**kw)
    elif os_name == "macos":
        from .macos import MacOSCollector
        c = MacOSCollector(**kw)
    else:
        c = GenericCollector(**kw)
    return c.probe()
