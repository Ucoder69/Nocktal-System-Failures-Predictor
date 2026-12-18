"""macOS collector (psutil + optional `powermetrics`). macOS exposes a real load average and CPU nice time but no
iowait/steal, no procs_running, no per-disk busy time and no user-space temperature API."""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import time

from .base import BaseCollector
from .bmc import RedfishPower

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

WHY = {
    "runq": "macOS has no procs_running equivalent", "cpu_iowait": "macOS does not report iowait",
    "cpu_steal": "macOS does not report steal time", "mem_swap_cached": "no macOS counterpart",
    "mem_writeback": "no macOS counterpart", "mem_slab_size": "no slab allocator on macOS",
    "mem_sunreclaim": "no slab allocator on macOS", "mem_hardware_corrupted": "no macOS counterpart",
    "mem_hugepages_free": "no hugepage counters on macOS", "mem_hugepages_rsvd": "no hugepage counters on macOS",
    "disk_util": "macOS exposes no per-disk busy time to unprivileged code",
    "disk_qu": "macOS exposes no average queue length", "disk_svctm": "macOS exposes no service time",
    "hardware_cpu1_temp": "no public temperature API (SMC access needs third-party tools)",
    "hardware_cpu2_temp": "no public temperature API", "hardware_mem1_temp": "no public temperature API",
    "hardware_mem2_temp": "no public temperature API", "hardware_mem_power": "powermetrics does not report DRAM power",
    "hardware_psu_power": "no PSU telemetry on Macs", "hardware_total_power": "no whole-system power API (Redfish N/A)",
}


class MacOSCollector(BaseCollector):
    os_family = "macos"

    def __init__(self, psutil_mod=None, runner=None, geteuid=None, which=shutil.which, redfish=None, **kw):
        super().__init__(**kw)
        self.os_label = f"macOS {platform.mac_ver()[0] or platform.release()}"
        self.ps = psutil_mod if psutil_mod is not None else psutil
        self._run = runner or (lambda cmd: subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=True).stdout)
        self._euid = geteuid if geteuid is not None else getattr(os, "geteuid", lambda: -1)
        self.which = which
        self._io_prev = None
        self._nic_up: dict = {}
        self._pm_ok = False
        self._pm_t = self._pm_v = None

    def _probe(self):
        R, ps = self.registry, self.ps
        for ch, why in WHY.items():
            R.unsupported(ch, why, "macOS")
        if ps is None:
            self.mark_all_unprobed_unsupported("psutil is not installed (pip install psutil)")
            return
        self.sources.append("psutil")
        for ch in ("cpu_load1", "cpu_load5", "cpu_load15"):
            R.supported(ch, "os.getloadavg", "macOS kernel", "load")
        for ch in ("cpu_user", "cpu_system", "cpu_nice", "cpu_not_idle"):
            R.supported(ch, "psutil.cpu_times_percent", "psutil", "percent")
        ps.cpu_times_percent(interval=None)
        vm = ps.virtual_memory()
        R.supported("mem_free", "psutil.virtual_memory().free", "psutil", "B")
        R.supported("mem_available_rate", "psutil.virtual_memory() available/total", "psutil", "fraction")
        if hasattr(vm, "active"):
            R.supported("mem_active", "psutil.virtual_memory().active", "psutil", "B")
        else:
            R.unsupported("mem_active", "psutil did not report active memory")
        R.supported("mem_swap_free", "psutil.swap_memory().free", "psutil", "B")
        io = ps.disk_io_counters()
        if io is not None and hasattr(io, "read_time"):
            for ch, u in (("disk_bps", "B/s"), ("disk_iops", "ops/s"), ("disk_await", "ms"), ("disk_rq", "B")):
                R.supported(ch, "psutil.disk_io_counters (deltas)", "psutil", u, "needs two samples")
            self._io_prev = (self.clock(), io)
        else:
            for ch in ("disk_bps", "disk_iops", "disk_await", "disk_rq"):
                R.unsupported(ch, "psutil.disk_io_counters unavailable")
        try:
            self._nic_up = {n: s.isup for n, s in ps.net_if_stats().items() if not n.startswith(("lo", "utun", "awdl", "llw", "bridge", "gif", "stf", "ap"))}
        except Exception:  # noqa: BLE001
            self._nic_up = {}
        if self._nic_up:
            R.supported("nic_down_cnt", "psutil.net_if_stats (isup transitions)", "psutil", "count",
                        "up->down transitions seen between samples")
        else:
            R.unsupported("nic_down_cnt", "no physical network interface found")
        pm = self.which("powermetrics")
        if pm and self._euid() == 0:
            try:
                self._pm_read()
                self._pm_ok = True
                R.supported("hardware_cpu_power", "powermetrics --samplers cpu_power", "Apple Silicon, root", "mW",
                            "polled at most every 30 s")
                self.sources.append("powermetrics")
            except Exception as e:  # noqa: BLE001
                R.unsupported("hardware_cpu_power", f"powermetrics gave no 'CPU Power' (Apple Silicon only): {str(e)[:80]}")
        else:
            R.unsupported("hardware_cpu_power", "needs root and /usr/bin/powermetrics (Apple Silicon)" if not pm else
                          "powermetrics requires root (run with sudo)")

    def _pm_read(self) -> float:
        now = self.clock()
        if self._pm_t is not None and now - self._pm_t < 30 and self._pm_v is not None:
            return self._pm_v
        text = self._run(["powermetrics", "--samplers", "cpu_power", "-n", "1", "-i", "1000"])
        m = re.search(r"CPU Power:\s*([0-9.]+)\s*mW", text)
        if not m:
            raise RuntimeError("no CPU Power line")
        self._pm_t, self._pm_v = now, float(m.group(1))
        return self._pm_v

    def _read(self, out):
        ps, R = self.ps, self.registry
        if ps is None:
            return
        try:
            a = os.getloadavg()
            for ch, v in zip(("cpu_load1", "cpu_load5", "cpu_load15"), a):
                self.put(out, ch, v)
        except OSError as e:
            for ch in ("cpu_load1", "cpu_load5", "cpu_load15"):
                self.fail(ch, str(e))
        t = ps.cpu_times_percent(interval=None)
        self.put(out, "cpu_user", t.user); self.put(out, "cpu_system", t.system)
        self.put(out, "cpu_nice", t.nice); self.put(out, "cpu_not_idle", 100.0 - t.idle)
        vm, sw = ps.virtual_memory(), ps.swap_memory()
        self.put(out, "mem_free", vm.free)
        if vm.total:
            self.put(out, "mem_available_rate", vm.available / vm.total)
        if R.get("mem_active").supported:
            self.put(out, "mem_active", vm.active)
        self.put(out, "mem_swap_free", sw.free)
        if self._io_prev is not None:
            io, now = ps.disk_io_counters(), self.clock()
            t0, p = self._io_prev
            self._io_prev = (now, io)
            dt = now - t0
            ops = (io.read_count + io.write_count) - (p.read_count + p.write_count)
            if dt > 0:
                self.put(out, "disk_bps", ((io.read_bytes + io.write_bytes) - (p.read_bytes + p.write_bytes)) / dt)
                self.put(out, "disk_iops", ops / dt)
                if ops > 0:
                    self.put(out, "disk_await", ((io.read_time + io.write_time) - (p.read_time + p.write_time)) / ops)
                    self.put(out, "disk_rq", ((io.read_bytes + io.write_bytes) - (p.read_bytes + p.write_bytes)) / ops)
                else:
                    self.put(out, "disk_await", 0.0); self.put(out, "disk_rq", 0.0)
        if R.get("nic_down_cnt").supported:
            now = {n: s.isup for n, s in ps.net_if_stats().items() if n in self._nic_up}
            downs = sum(1 for n, up in now.items() if self._nic_up.get(n) and not up)
            self._nic_up.update(now)
            self.put(out, "nic_down_cnt", float(downs))
        if self._pm_ok:
            try:
                self.put(out, "hardware_cpu_power", self._pm_read())
            except Exception as e:  # noqa: BLE001
                self.fail("hardware_cpu_power", str(e)[:100])
