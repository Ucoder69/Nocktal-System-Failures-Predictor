"""Windows Performance Counter (PDH) access through ctypes (no subprocess, no extra package) and an optional
hardware-monitor reader (LibreHardwareMonitor / OpenHardwareMonitor WMI namespaces).

Both classes are tiny backends with injectable replacements, so the Windows collector is testable on any OS.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from typing import Callable, Optional


class PdhCounters:
    """Persistent PDH query. Counter paths are English (PdhAddEnglishCounter) so they work on localized Windows."""
    PDH_FMT_DOUBLE = 0x00000200

    def __init__(self):
        self.ok = False
        self.reason = ""
        self._counters: dict = {}
        if sys.platform != "win32":
            self.reason = "PDH is only available on Windows"
            return
        try:
            import ctypes
            from ctypes import wintypes
            self._ct = ctypes
            self._pdh = ctypes.WinDLL("pdh")

            class _U(ctypes.Union):
                _fields_ = [("longValue", wintypes.LONG), ("doubleValue", ctypes.c_double), ("largeValue", ctypes.c_longlong)]

            class _VAL(ctypes.Structure):
                _anonymous_ = ("u",)
                _fields_ = [("CStatus", wintypes.DWORD), ("u", _U)]
            self._VAL = _VAL
            self._q = wintypes.HANDLE()
            if self._pdh.PdhOpenQueryW(None, 0, ctypes.byref(self._q)) != 0:
                self.reason = "PdhOpenQuery failed"
                return
            self.ok = True
        except Exception as e:  # noqa: BLE001
            self.reason = f"PDH unavailable: {e}"

    def add(self, path: str) -> bool:
        if not self.ok:
            return False
        h = self._ct.c_void_p()
        status = self._pdh.PdhAddEnglishCounterW(self._q, path, 0, self._ct.byref(h))
        if status != 0:
            return False
        self._counters[path] = h
        return True

    def collect(self):
        if self.ok:
            self._pdh.PdhCollectQueryData(self._q)

    def value(self, path: str) -> Optional[float]:
        h = self._counters.get(path)
        if h is None:
            return None
        v = self._VAL()
        if self._pdh.PdhGetFormattedCounterValue(h, self.PDH_FMT_DOUBLE, None, self._ct.byref(v)) != 0:
            return None  # e.g. first sample of a rate counter (PDH_CALC_NEGATIVE_DENOMINATOR)
        return float(v.doubleValue) if v.CStatus in (0, 1) else None


class HardwareMonitorWmi:
    """Reads sensors published by LibreHardwareMonitor / OpenHardwareMonitor (they must be running; admin rights
    are normally needed by that tool, not by Nocktal). Uses PowerShell Get-CimInstance, at most once per `min_interval`."""
    NAMESPACES = ("root/LibreHardwareMonitor", "root/OpenHardwareMonitor")

    def __init__(self, query: Optional[Callable[[str], list]] = None, min_interval: float = 30.0, clock=time.monotonic):
        self._query = query or self._powershell
        self.min_interval, self.clock = min_interval, clock
        self.namespace: Optional[str] = None
        self._cache: list = []
        self._t: Optional[float] = None
        self.reason = ""

    @staticmethod
    def _powershell(ns: str) -> list:
        cmd = f"Get-CimInstance -Namespace {ns} -ClassName Sensor -ErrorAction Stop | " \
              f"Select-Object Name,SensorType,Value,Identifier | ConvertTo-Json -Compress"
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
                             capture_output=True, text=True, timeout=20, check=True).stdout.strip()
        if not out:
            return []
        d = json.loads(out)
        return d if isinstance(d, list) else [d]

    def probe(self) -> bool:
        errs = []
        for ns in self.NAMESPACES:
            try:
                rows = self._query(ns)
            except Exception as e:  # noqa: BLE001
                errs.append(f"{ns.split('/')[-1]}: not running/accessible")
                continue
            if rows:
                self.namespace, self._cache, self._t = ns, rows, self.clock()
                return True
        self.reason = "LibreHardwareMonitor/OpenHardwareMonitor is not running (" + "; ".join(errs) + ")"
        return False

    def sensors(self) -> list:
        now = self.clock()
        if self._t is None or now - self._t >= self.min_interval:
            self._cache, self._t = self._query(self.namespace), now
        return self._cache
