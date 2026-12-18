"""Windows collector.

Sources: psutil, PDH performance counters (ctypes, one persistent query), psutil NIC state, optional
LibreHardwareMonitor/OpenHardwareMonitor sensors and optional Redfish. Windows has no load average, iowait, steal,
nice, slab, hugepage or `Active` list counters: those channels are reported UNSUPPORTED. Nothing is derived from
CPU utilisation or from a differently-defined counter.
"""
from __future__ import annotations

import platform

from .base import BaseCollector
from .bmc import RedfishPower
from .winperf import HardwareMonitorWmi, PdhCounters

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

PD = r"\PhysicalDisk(_Total)"
C_FREE = r"\Memory\Free & Zero Page List Bytes"
C_IDLE, C_BYTES, C_XFER = PD + r"\% Idle Time", PD + r"\Disk Bytes/sec", PD + r"\Disk Transfers/sec"
C_LAT, C_QUEUE, C_SIZE = PD + r"\Avg. Disk sec/Transfer", PD + r"\Avg. Disk Queue Length", PD + r"\Avg. Disk Bytes/Transfer"

NO_EQUIV = {
    "cpu_load1": "Windows has no load average (psutil's emulation is CPU-utilisation based, which is not the same quantity)",
    "cpu_load5": "Windows has no load average", "cpu_load15": "Windows has no load average",
    "runq": "Processor Queue Length counts only waiting threads; Linux procs_running also counts running ones",
    "cpu_nice": "Windows has no nice time", "cpu_iowait": "Windows does not report CPU iowait",
    "cpu_steal": "Windows (non-Hyper-V guest) does not report steal time",
    "mem_swap_cached": "no Windows counterpart of SwapCached", "mem_active": "Windows has no Active/Inactive page lists",
    "mem_writeback": "no Windows counterpart of Writeback (Modified Page List is a different quantity)",
    "mem_slab_size": "no slab allocator on Windows (pool counters are different quantities)",
    "mem_sunreclaim": "no slab allocator on Windows",
    "mem_hardware_corrupted": "Windows exposes memory errors only through WHEA event logs (exception log, out of scope)",
    "mem_hugepages_free": "Windows large pages have no free/reserved counters",
    "mem_hugepages_rsvd": "Windows large pages have no free/reserved counters",
    "disk_svctm": "Windows has no pure service-time counter (Avg. Disk sec/Transfer includes queueing, i.e. await)",
}


class WindowsCollector(BaseCollector):
    os_family = "windows"

    def __init__(self, perf=None, hwmon=None, redfish=None, psutil_mod=None, **kw):
        super().__init__(**kw)
        self.os_label = f"Windows {platform.release()} ({platform.version()})"
        self.perf = perf if perf is not None else PdhCounters()
        self.hwmon = hwmon if hwmon is not None else HardwareMonitorWmi()
        self.redfish = redfish if redfish is not None else RedfishPower()
        self.ps = psutil_mod if psutil_mod is not None else psutil
        self._nic_up: dict = {}
        self._hw_map: dict = {}
        self._rf_ok = False
        self._hw_ok = False
        self._pdh_paths: dict = {}

    def _probe(self):
        R, ps = self.registry, self.ps
        for ch, why in NO_EQUIV.items():
            R.unsupported(ch, why, "Windows")
        if ps is not None:
            self.sources.append("psutil")
            for ch in ("cpu_user", "cpu_system", "cpu_not_idle"):
                R.supported(ch, "psutil.cpu_times_percent", "psutil", "percent", "percent of all logical CPUs")
            R.supported("mem_available_rate", "psutil.virtual_memory available/total", "psutil", "fraction")
            R.supported("mem_swap_free", "psutil.swap_memory().free (page file)", "psutil", "B",
                        "Windows page file, not a Linux swap partition")
            ps.cpu_times_percent(interval=None)
            try:
                self._nic_up = {n: s.isup for n, s in ps.net_if_stats().items() if self._physical_nic(n)}
            except Exception:  # noqa: BLE001
                self._nic_up = {}
            if self._nic_up:
                R.supported("nic_down_cnt", "psutil.net_if_stats (isup transitions)", "psutil", "count",
                            "counts up->down transitions seen between samples; can miss flaps shorter than the interval")
            else:
                R.unsupported("nic_down_cnt", "no physical network adapter reported by psutil")
        else:
            for ch in ("cpu_user", "cpu_system", "cpu_not_idle", "mem_available_rate", "mem_swap_free", "nic_down_cnt"):
                R.unsupported(ch, "psutil is not installed (pip install psutil)")
        # PDH counters
        want = {"mem_free": (C_FREE, "B"), "disk_util": (C_IDLE, "percent"), "disk_bps": (C_BYTES, "B/s"),
                "disk_iops": (C_XFER, "ops/s"), "disk_await": (C_LAT, "s"), "disk_qu": (C_QUEUE, "count"),
                "disk_rq": (C_SIZE, "B")}
        if self.perf.ok:
            self.sources.append("PDH performance counters")
            for ch, (path, unit) in want.items():
                if self.perf.add(path):
                    self._pdh_paths[ch] = path
                    R.supported(ch, "PDH " + path, "Windows Performance Counters", unit,
                                "100 - %Idle Time" if ch == "disk_util" else "needs two samples" if "/sec" in path else "")
            self.perf.collect()
        for ch in want:
            if R.get(ch).state == "unprobed":
                R.unsupported(ch, f"PDH counter not available ({self.perf.reason or 'counter missing; run `lodctr /R`'})")
        # optional hardware monitor
        self._hw_ok = self.hwmon.probe()
        if self._hw_ok:
            self.sources.append(f"{self.hwmon.namespace.split('/')[-1]} (WMI)")
            for s in self.hwmon.sensors():
                ch = self._map_sensor(s)
                if ch and ch not in self._hw_map:
                    self._hw_map[ch] = (s["Identifier"], s["SensorType"])
                    R.supported(ch, f"{self.hwmon.namespace.split('/')[-1]} sensor '{s['Name']}'", "LibreHardwareMonitor running (admin)",
                                "C" if s["SensorType"] == "Temperature" else "W")
        self._rf_ok = self.redfish.probe() if self.redfish.configured else False
        if self._rf_ok:
            self.sources.append("Redfish")
            red = self.redfish.read()
            if red["total"] is not None and "hardware_total_power" not in self._hw_map:
                R.supported("hardware_total_power", "Redfish PowerConsumedWatts", "BMC with Redfish", "W")
            if red["psu"] is not None:
                R.supported("hardware_psu_power", "Redfish PowerSupplies", "BMC with Redfish", "W")
        hw_why = ("needs LibreHardwareMonitor/OpenHardwareMonitor running (" + (self.hwmon.reason or "not detected") +
                  "); Windows itself exposes no CPU/DIMM temperature or power counters. ACPI thermal zones are not "
                  "tied to the CPU and are not used")
        for ch in ("hardware_cpu1_temp", "hardware_cpu2_temp", "hardware_mem1_temp", "hardware_mem2_temp",
                   "hardware_cpu_power", "hardware_mem_power"):
            if R.get(ch).state == "unprobed":
                R.unsupported(ch, hw_why, "LibreHardwareMonitor WMI")
        for ch in ("hardware_total_power", "hardware_psu_power"):
            if R.get(ch).state == "unprobed":
                R.unsupported(ch, "needs a BMC (set NOCKTAL_REDFISH_URL) ; " + ("Redfish: " + self.redfish.reason if self.redfish.configured else "not configured"), "BMC")

    @staticmethod
    def _physical_nic(name: str) -> bool:
        n = name.lower()
        return not any(x in n for x in ("loopback", "vethernet", "virtual", "vmware", "bluetooth", "pseudo", "isatap", "teredo"))

    @staticmethod
    def _map_sensor(s: dict):
        name, typ = s.get("Name", "").lower(), s.get("SensorType")
        ident = s.get("Identifier", "").lower()
        if typ == "Temperature":
            if "cpu package" in name or name == "cpu package":
                return "hardware_cpu1_temp" if "/cpu/0/" in ident or "/intelcpu/0" in ident or "/amdcpu/0" in ident else \
                    "hardware_cpu2_temp" if "/cpu/1/" in ident or "/intelcpu/1" in ident or "/amdcpu/1" in ident else "hardware_cpu1_temp"
            if "dimm" in name:
                return "hardware_mem1_temp" if name.endswith(("1", "#1")) or "#" not in name else "hardware_mem2_temp"
        if typ == "Power":
            if name == "cpu package":
                return "hardware_cpu_power"
            if "dram" in name or name in ("cpu memory", "memory"):
                return "hardware_mem_power"
        return None

    def _read(self, out):
        R, ps = self.registry, self.ps
        if ps is not None:
            t = ps.cpu_times_percent(interval=None)
            self.put(out, "cpu_user", t.user); self.put(out, "cpu_system", t.system)
            self.put(out, "cpu_not_idle", 100.0 - t.idle)
            vm, sw = ps.virtual_memory(), ps.swap_memory()
            if vm.total:
                self.put(out, "mem_available_rate", vm.available / vm.total)
            self.put(out, "mem_swap_free", sw.free)
            if R.get("nic_down_cnt").supported:
                try:
                    now = {n: s.isup for n, s in ps.net_if_stats().items() if self._physical_nic(n)}
                    downs = sum(1 for n, up in now.items() if self._nic_up.get(n) and not up)
                    self._nic_up = now
                    self.put(out, "nic_down_cnt", float(downs))
                except Exception as e:  # noqa: BLE001
                    self.fail("nic_down_cnt", str(e)[:100])
        if self._pdh_paths:
            self.perf.collect()
            for ch, path in self._pdh_paths.items():
                v = self.perf.value(path)
                if v is None:
                    self.fail(ch, "counter returned no valid data yet (first sample or counter reset)")
                    continue
                if ch == "disk_util":
                    v = 100.0 - v       # %Idle Time -> busy percent
                self.put(out, ch, v)
        if self._hw_ok and self._hw_map:
            try:
                by_id = {s["Identifier"]: s for s in self.hwmon.sensors()}
            except Exception as e:  # noqa: BLE001
                for ch in self._hw_map:
                    self.fail(ch, f"hardware monitor query failed: {str(e)[:100]}")
                by_id = {}
            for ch, (ident, _) in self._hw_map.items():
                v = by_id.get(ident, {}).get("Value")
                if isinstance(v, (int, float)):
                    self.put(out, ch, float(v))
                elif by_id:
                    self.fail(ch, "sensor reported no value")
        if self._rf_ok:
            try:
                red = self.redfish.read()
                if red["total"] is not None and "hardware_total_power" not in out and R.get("hardware_total_power").supported:
                    self.put(out, "hardware_total_power", red["total"])
                if red["psu"] is not None and R.get("hardware_psu_power").supported:
                    self.put(out, "hardware_psu_power", red["psu"])
            except Exception as e:  # noqa: BLE001
                for ch in ("hardware_total_power", "hardware_psu_power"):
                    self.fail(ch, f"Redfish failed: {str(e)[:100]}")
