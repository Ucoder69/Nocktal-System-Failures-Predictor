"""Linux collector: /proc, /sys and optional IPMI/Redfish. psutil is only a fallback; nothing here needs root
except RAPL energy counters (kernel >= 5.10 restricts them) and IPMI.

All filesystem roots are injectable so the parsers can be tested against fixture directories.
"""
from __future__ import annotations

import os
import platform
from pathlib import Path

from .base import BaseCollector
from .bmc import IpmiDcmi, RedfishPower

_SKIP_DISK = ("loop", "ram", "zram", "dm-", "md", "sr", "fd", "nbd", "mtdblock")
_SKIP_NIC = ("lo", "veth", "docker", "br-", "virbr", "tun", "tap", "cni", "flannel", "cali", "vxlan", "kube", "bond", "dummy")


def _read(p: Path) -> str:
    return p.read_text().strip()


class LinuxCollector(BaseCollector):
    os_family = "linux"

    def __init__(self, proc_root="/proc", sys_root="/sys", ipmi: IpmiDcmi | None = None,
                 redfish: RedfishPower | None = None, **kw):
        super().__init__(**kw)
        self.proc, self.sys = Path(proc_root), Path(sys_root)
        self.ipmi = ipmi if ipmi is not None else IpmiDcmi()
        self.redfish = redfish if redfish is not None else RedfishPower()
        self.os_label = f"Linux {platform.release()}" if proc_root == "/proc" else "Linux (fixture)"
        self._cpu_prev = self._disk_prev = self._nic_prev = self._rapl_prev = None
        self._have = set()
        self._rapl = []          # [(channel, energy_path, max_range)]
        self._hwmon_cpu = {}     # channel -> input path
        self._hwmon_mem = {}
        self._disks: list = []
        self._nics: list = []

    # ------------------------------------------------------------------ probe
    def _probe(self):
        R = self.registry
        # CPU load / scheduler
        if (self.proc / "loadavg").exists():
            for ch in ("cpu_load1", "cpu_load5", "cpu_load15"):
                R.supported(ch, "/proc/loadavg", "Linux kernel", "load")
            self.sources.append("/proc/loadavg")
        else:
            for ch in ("cpu_load1", "cpu_load5", "cpu_load15"):
                R.unsupported(ch, "/proc/loadavg not readable")
        stat = self.proc / "stat"
        if stat.exists():
            self.sources.append("/proc/stat")
            for ch in ("cpu_user", "cpu_system", "cpu_nice", "cpu_iowait", "cpu_steal", "cpu_not_idle"):
                R.supported(ch, "/proc/stat (delta of jiffies)", "Linux kernel", "percent",
                            "needs two samples; percent of all CPUs")
            if "procs_running" in stat.read_text():
                R.supported("runq", "/proc/stat procs_running", "Linux kernel", "count",
                            "includes the running task(s); instantaneous value")
            else:
                R.unsupported("runq", "procs_running missing from /proc/stat")
            self._cpu_prev = self._cpu_snapshot()
        else:
            for ch in ("cpu_user", "cpu_system", "cpu_nice", "cpu_iowait", "cpu_steal", "cpu_not_idle", "runq"):
                R.unsupported(ch, "/proc/stat not readable")
        # memory
        mi = self._meminfo()
        if mi is not None:
            self.sources.append("/proc/meminfo")
            for ch, key in (("mem_free", "MemFree"), ("mem_swap_cached", "SwapCached"), ("mem_swap_free", "SwapFree"),
                            ("mem_active", "Active"), ("mem_writeback", "Writeback"), ("mem_slab_size", "Slab"),
                            ("mem_sunreclaim", "SUnreclaim"), ("mem_hardware_corrupted", "HardwareCorrupted"),
                            ("mem_hugepages_free", "HugePages_Free"), ("mem_hugepages_rsvd", "HugePages_Rsvd")):
                if key in mi:
                    R.supported(ch, f"/proc/meminfo {key}", "Linux kernel", "pages" if "Huge" in key else "kB")
                elif key == "HardwareCorrupted":
                    R.unsupported(ch, "kernel built without CONFIG_MEMORY_FAILURE (no HardwareCorrupted line)",
                                  "/proc/meminfo")
                else:
                    R.unsupported(ch, f"{key} missing from /proc/meminfo", "/proc/meminfo")
            if "MemTotal" in mi and ("MemAvailable" in mi):
                R.supported("mem_available_rate", "/proc/meminfo MemAvailable/MemTotal", "Linux kernel >= 3.14", "fraction")
            else:
                R.unsupported("mem_available_rate", "MemAvailable (kernel >= 3.14) or MemTotal missing", "/proc/meminfo")
        else:
            for ch in [c for c in self.registry._s if c.startswith("mem_")]:
                R.unsupported(ch, "/proc/meminfo not readable")
        # disks
        self._disks = self._list_disks()
        ds = self.proc / "diskstats"
        if ds.exists() and self._disks:
            self.sources.append("/proc/diskstats")
            for ch, unit in (("disk_util", "percent"), ("disk_bps", "B/s"), ("disk_iops", "ops/s"), ("disk_await", "ms"),
                             ("disk_qu", "count"), ("disk_rq", "sectors"), ("disk_svctm", "ms")):
                R.supported(ch, "/proc/diskstats (iostat -x formulas, whole disks)", "Linux kernel", unit,
                            "idle interval (no completed I/O) reports 0 for latency/size, as iostat does" if ch in
                            ("disk_await", "disk_svctm", "disk_rq") else "")
            self._disk_prev = self._disk_snapshot()
        else:
            why = "/proc/diskstats not readable" if not ds.exists() else "no physical block devices found (container?)"
            for ch in ("disk_util", "disk_bps", "disk_iops", "disk_await", "disk_qu", "disk_rq", "disk_svctm"):
                R.unsupported(ch, why)
        # NIC down events
        self._nics = self._list_nics()
        if self._nics:
            self.sources.append("/proc/net/dev + /sys/class/net/*/carrier_down_count")
            R.supported("nic_down_cnt", "/sys/class/net/<if>/carrier_down_count", "kernel >= 4.7, physical NIC", "count",
                        "link-down events summed over physical NICs since the previous sample")
            self._nic_prev = self._nic_snapshot()
        else:
            R.unsupported("nic_down_cnt", "no physical NIC exposing carrier_down_count (needs kernel >= 4.7)")
        self._probe_temps()
        self._probe_power()

    # ------------------------------------------------------------------ temperature
    def _probe_temps(self):
        R = self.registry
        hw = self.sys / "class" / "hwmon"
        cpu_idx, mem_idx = 0, 0
        if hw.exists():
            for d in sorted(hw.glob("hwmon*"), key=lambda p: int(p.name[5:]) if p.name[5:].isdigit() else 0):
                try:
                    name = _read(d / "name")
                except OSError:
                    continue
                inputs = {p.name[:-6]: p for p in d.glob("temp*_input")}
                if not inputs:
                    continue
                labels = {}
                for k in inputs:
                    try:
                        labels[k] = _read(d / f"{k}_label")
                    except OSError:
                        labels[k] = ""
                if name == "coretemp":
                    for k, lab in labels.items():
                        if lab.startswith("Package id "):
                            n = int(lab.split()[-1])
                            if n in (0, 1):
                                self._hwmon_cpu[f"hardware_cpu{n + 1}_temp"] = inputs[k]
                elif name in ("k10temp", "zenpower"):
                    pick = next((k for k, l in labels.items() if l in ("Tdie", "Tctl")), None) or next(iter(sorted(inputs)))
                    if cpu_idx < 2:
                        self._hwmon_cpu.setdefault(f"hardware_cpu{cpu_idx + 1}_temp", inputs[pick])
                    cpu_idx += 1
                elif name in ("jc42", "spd5118") or name.startswith("ddr"):
                    if mem_idx < 2:
                        self._hwmon_mem[f"hardware_mem{mem_idx + 1}_temp"] = inputs[sorted(inputs)[0]]
                    mem_idx += 1
        tz = self.sys / "class" / "thermal"
        if "hardware_cpu1_temp" not in self._hwmon_cpu and tz.exists():
            for z in sorted(tz.glob("thermal_zone*")):
                try:
                    if _read(z / "type") in ("x86_pkg_temp", "cpu-thermal", "cpu_thermal"):
                        self._hwmon_cpu["hardware_cpu1_temp"] = z / "temp"
                        break
                except OSError:
                    pass
        for ch, p in {**self._hwmon_cpu, **self._hwmon_mem}.items():
            R.supported(ch, str(p).replace(str(self.sys), "/sys"), "hwmon/thermal driver (coretemp, k10temp, jc42, ...)", "mC")
        self.sources += (["/sys/class/hwmon"] if (self._hwmon_cpu or self._hwmon_mem) else [])
        reason = ("no hwmon/thermal driver exposes it (virtual machine, container, or driver not loaded; "
                  "try `sensors-detect`)")
        for ch in ("hardware_cpu1_temp", "hardware_cpu2_temp", "hardware_mem1_temp", "hardware_mem2_temp"):
            if R.get(ch).state == "unprobed":
                R.unsupported(ch, reason, "/sys/class/hwmon, /sys/class/thermal")

    # ------------------------------------------------------------------ power
    def _probe_power(self):
        R = self.registry
        base = self.sys / "class" / "powercap"
        denied = False
        if base.exists():
            zones = {}
            for d in list(base.glob("intel-rapl:*")) + list(base.glob("intel-rapl:*/intel-rapl:*")):
                zones.setdefault(str(d.resolve()), d)      # sysfs lists sub-zones both nested and at top level
            for d in sorted(zones.values(), key=lambda p: p.name):
                parts = d.name.split(":")
                try:
                    name = _read(d / "name")
                    ch = "hardware_cpu_power" if len(parts) == 2 and name.startswith("package") else \
                        "hardware_mem_power" if len(parts) == 3 and name == "dram" else None
                    if ch is None:
                        continue
                    e = d / "energy_uj"
                    int(_read(e))
                    mr = int(_read(d / "max_energy_range_uj")) if (d / "max_energy_range_uj").exists() else 2 ** 32
                    self._rapl.append((ch, e, mr))
                except PermissionError:
                    denied = True
                except (OSError, ValueError):
                    pass
        for ch in ("hardware_cpu_power", "hardware_mem_power"):
            if any(c == ch for c, _, _ in self._rapl):
                R.supported(ch, "/sys/class/powercap/intel-rapl (energy_uj delta)", "RAPL-capable CPU", "W",
                            "package-domain energy (CPU) / DRAM-domain energy; needs two samples")
        if self._rapl:
            self.sources.append("/sys/class/powercap (RAPL)")
            self._rapl_prev = self._rapl_snapshot()
        for ch in ("hardware_cpu_power", "hardware_mem_power"):
            if R.get(ch).state == "unprobed":
                R.unsupported(ch, "RAPL energy_uj not readable (run as root; kernel >= 5.10 restricts it)" if denied else
                              ("RAPL has no DRAM domain on this CPU" if ch == "hardware_mem_power" and base.exists() and
                               self._rapl else "no RAPL powercap interface (non-Intel/AMD-Zen3+ CPU, VM or old kernel)"),
                              "/sys/class/powercap")
        # whole-system / PSU power: BMC only. Never estimated from CPU/DRAM power.
        self._ipmi_ok = self.ipmi.probe()
        self._rf_ok = self.redfish.probe() if self.redfish.configured else False
        if self._rf_ok:
            self.sources.append("Redfish")
            red = self.redfish.read()
            if red["total"] is not None:
                R.supported("hardware_total_power", "Redfish PowerControl.PowerConsumedWatts", "BMC with Redfish", "W")
            if red["psu"] is not None:
                R.supported("hardware_psu_power", "Redfish PowerSupplies[].PowerOutputWatts (sum)", "BMC with Redfish", "W")
        if self._ipmi_ok:
            self.sources.append("IPMI DCMI")
            if R.get("hardware_total_power").state == "unprobed":
                R.supported("hardware_total_power", "ipmitool dcmi power reading", "ipmitool + BMC", "W",
                            "polled at most every 30 s")
        why = ("needs a BMC: install ipmitool (IPMI DCMI) or set NOCKTAL_REDFISH_URL. IPMI: " + self.ipmi.reason +
               ("; Redfish: " + self.redfish.reason if self.redfish.configured else ""))
        for ch in ("hardware_total_power", "hardware_psu_power"):
            if R.get(ch).state == "unprobed":
                R.unsupported(ch, why if ch == "hardware_total_power" else
                              "PSU output power is only reported by a BMC (Redfish PowerSupplies); " +
                              ("Redfish did not report it" if self._rf_ok else "NOCKTAL_REDFISH_URL not configured / reachable"),
                              "BMC")

    # ------------------------------------------------------------------ snapshots
    def _cpu_snapshot(self):
        for line in (self.proc / "stat").read_text().splitlines():
            if line.startswith("cpu "):
                v = [float(x) for x in line.split()[1:]]
                v += [0.0] * (10 - len(v))
                return self.clock(), v
        return None

    def _meminfo(self):
        p = self.proc / "meminfo"
        if not p.exists():
            return None
        out = {}
        for line in p.read_text().splitlines():
            k, _, rest = line.partition(":")
            f = rest.split()
            if f:
                out[k] = (float(f[0]), f[1] if len(f) > 1 else None)
        return out

    def _list_disks(self):
        blk = self.sys / "block"
        if not blk.exists():
            return []
        return sorted(p.name for p in blk.iterdir() if not p.name.startswith(_SKIP_DISK))

    def _disk_snapshot(self):
        rows = {}
        for line in (self.proc / "diskstats").read_text().splitlines():
            f = line.split()
            if len(f) >= 14 and f[2] in self._disks:
                rows[f[2]] = [float(x) for x in f[3:14]]
        return self.clock(), rows

    def _list_nics(self):
        base = self.sys / "class" / "net"
        if not base.exists():
            return []
        out = []
        for p in sorted(base.iterdir()):
            if p.name.startswith(_SKIP_NIC) or not (p / "device").exists():
                continue
            if (p / "carrier_down_count").exists():
                out.append(p.name)
        return out

    def _nic_snapshot(self):
        return {n: int(_read(self.sys / "class" / "net" / n / "carrier_down_count")) for n in self._nics}

    def _rapl_snapshot(self):
        return self.clock(), [int(_read(e)) for _, e, _ in self._rapl]

    # ------------------------------------------------------------------ read
    def _read(self, out):
        R = self.registry
        reg = lambda ch: R.get(ch).state in ("collecting", "unavailable")
        if reg("cpu_load1"):
            try:
                a = _read(self.proc / "loadavg").split()
                for ch, v in zip(("cpu_load1", "cpu_load5", "cpu_load15"), a[:3]):
                    self.put(out, ch, float(v))
            except (OSError, ValueError) as e:
                for ch in ("cpu_load1", "cpu_load5", "cpu_load15"):
                    self.fail(ch, f"cannot read /proc/loadavg: {e}")
        if reg("cpu_user"):
            self._read_cpu(out)
        if reg("runq"):
            try:
                for line in (self.proc / "stat").read_text().splitlines():
                    if line.startswith("procs_running"):
                        self.put(out, "runq", float(line.split()[1]))
            except (OSError, ValueError) as e:
                self.fail("runq", str(e))
        self._read_mem(out)
        if reg("disk_bps"):
            self._read_disk(out)
        if reg("nic_down_cnt"):
            self._read_nic(out)
        for ch, p in {**self._hwmon_cpu, **self._hwmon_mem}.items():
            try:
                self.put(out, ch, float(_read(p)), "mC")
            except (OSError, ValueError) as e:
                self.fail(ch, f"read failed: {e}")
        self._read_power(out)

    def _read_cpu(self, out):
        cur = self._cpu_snapshot()
        prev, self._cpu_prev = self._cpu_prev, cur
        names = ("cpu_user", "cpu_system", "cpu_nice", "cpu_iowait", "cpu_steal", "cpu_not_idle")
        if prev is None or cur is None:
            for ch in names:
                self.fail(ch, "first sample: needs two /proc/stat readings")
            return
        d = [c - p for c, p in zip(cur[1], prev[1])]
        user, nice, system, idle, iowait, irq, softirq, steal = d[:8]
        total = user + nice + system + idle + iowait + irq + softirq + steal   # guest is already inside user
        if total <= 0:
            for ch in names:
                self.fail(ch, "no CPU time elapsed between samples")
            return
        pct = lambda x: 100.0 * x / total
        self.put(out, "cpu_user", pct(user)); self.put(out, "cpu_system", pct(system))
        self.put(out, "cpu_nice", pct(nice)); self.put(out, "cpu_iowait", pct(iowait))
        self.put(out, "cpu_steal", pct(steal)); self.put(out, "cpu_not_idle", 100.0 - pct(idle))

    def _read_mem(self, out):
        mi = self._meminfo()
        R = self.registry
        if mi is None:
            for s in R.all():
                if s.channel.startswith("mem_"):
                    self.fail(s.channel, "cannot read /proc/meminfo")
            return
        for s in R.all():
            if not s.channel.startswith("mem_") or s.state not in ("collecting", "unavailable"):
                continue
            if s.channel == "mem_available_rate":
                if mi.get("MemTotal", (0,))[0] > 0 and "MemAvailable" in mi:
                    self.put(out, s.channel, mi["MemAvailable"][0] / mi["MemTotal"][0])
                else:
                    self.fail(s.channel, "MemTotal/MemAvailable unreadable")
                continue
            key = s.source.split()[-1]
            if key in mi:
                v, unit = mi[key]
                self.put(out, s.channel, v, "kB" if unit == "kB" else s.raw_unit)
            else:
                self.fail(s.channel, f"{key} missing")

    def _read_disk(self, out):
        names = ("disk_util", "disk_bps", "disk_iops", "disk_await", "disk_qu", "disk_rq", "disk_svctm")
        try:
            cur = self._disk_snapshot()
        except OSError as e:
            for ch in names:
                self.fail(ch, f"cannot read /proc/diskstats: {e}")
            return
        prev, self._disk_prev = self._disk_prev, cur
        if prev is None:
            for ch in names:
                self.fail(ch, "first sample: needs two /proc/diskstats readings")
            return
        dt = cur[0] - prev[0]
        devs = [d for d in cur[1] if d in prev[1]]
        if dt <= 0 or not devs:
            for ch in names:
                self.fail(ch, "no elapsed time or no devices")
            return
        # per-device deltas: [reads, _, sect_r, ms_r, writes, _, sect_w, ms_w, inflight, ms_io, ms_weighted]
        D = {d: [c - p for c, p in zip(cur[1][d], prev[1][d])] for d in devs}
        ops = sum(v[0] + v[4] for v in D.values())
        sect = sum(v[2] + v[6] for v in D.values())
        self.put(out, "disk_bps", sect * 512.0 / dt)
        self.put(out, "disk_iops", ops / dt)
        # %util: mean over disks of busy-time fraction (a disk can only be 100% busy; the mean is the fleet-style aggregate)
        self.put(out, "disk_util", sum(v[9] for v in D.values()) / len(D) / (dt * 1000.0) * 100.0)
        self.put(out, "disk_qu", sum(v[10] for v in D.values()) / (dt * 1000.0))
        if ops > 0:
            self.put(out, "disk_await", sum(v[3] + v[7] for v in D.values()) / ops)
            self.put(out, "disk_svctm", sum(v[9] for v in D.values()) / ops)
            self.put(out, "disk_rq", sect / ops)
        else:  # iostat convention for an interval without completed I/O
            self.put(out, "disk_await", 0.0); self.put(out, "disk_svctm", 0.0); self.put(out, "disk_rq", 0.0)

    def _read_nic(self, out):
        try:
            cur = self._nic_snapshot()
        except (OSError, ValueError) as e:
            self.fail("nic_down_cnt", f"cannot read carrier_down_count: {e}")
            return
        prev, self._nic_prev = self._nic_prev, cur
        if prev is None:
            self.fail("nic_down_cnt", "first sample")
            return
        delta = sum(max(0, cur[n] - prev.get(n, cur[n])) for n in cur)
        self.put(out, "nic_down_cnt", float(delta))

    def _read_power(self, out):
        R = self.registry
        if self._rapl and (R.get("hardware_cpu_power").supported or R.get("hardware_mem_power").supported):
            try:
                cur = self._rapl_snapshot()
            except (OSError, ValueError) as e:
                for ch in ("hardware_cpu_power", "hardware_mem_power"):
                    self.fail(ch, f"RAPL read failed: {e}")
                cur = None
            prev, self._rapl_prev = self._rapl_prev, cur
            if cur is not None and prev is not None and cur[0] > prev[0]:
                dt = cur[0] - prev[0]
                sums = {}
                for (ch, _, mr), c, p in zip(self._rapl, cur[1], prev[1]):
                    delta = c - p if c >= p else c + mr - p     # counter wrap
                    sums[ch] = sums.get(ch, 0.0) + delta / 1e6 / dt
                for ch, w in sums.items():
                    self.put(out, ch, w, "W")
            elif cur is not None:
                for ch in ("hardware_cpu_power", "hardware_mem_power"):
                    self.fail(ch, "first sample")
        red = None
        if self._rf_ok:
            try:
                red = self.redfish.read()
            except Exception as e:  # noqa: BLE001
                for ch in ("hardware_total_power", "hardware_psu_power"):
                    self.fail(ch, f"Redfish query failed: {str(e)[:100]}")
        if red:
            if red["total"] is not None and R.get("hardware_total_power").supported:
                self.put(out, "hardware_total_power", red["total"], "W")
            if red["psu"] is not None and R.get("hardware_psu_power").supported:
                self.put(out, "hardware_psu_power", red["psu"], "W")
        if "hardware_total_power" not in out and self._ipmi_ok and R.get("hardware_total_power").supported:
            try:
                self.put(out, "hardware_total_power", self.ipmi.read(), "W")
            except Exception as e:  # noqa: BLE001
                self.fail("hardware_total_power", f"IPMI read failed: {str(e)[:100]}")
