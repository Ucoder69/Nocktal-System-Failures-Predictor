"""Collector, unit-normalization, diagnostics and compatibility tests. No real hardware or OS is required:
platform detection is mocked, Linux is read from fixture /proc and /sys trees, Windows uses fake PDH/WMI backends."""
import json
import math
import types
from collections import namedtuple
from datetime import datetime, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient

import run as app_module
from collector import (COLLECTING, UNAVAILABLE, UNSUPPORTED, GenericCollector, create_collector, detect_os)
from collector.base import BaseCollector, Reading
from collector.bmc import IpmiDcmi, RedfishPower
from collector.compare import classify, compare_pipeline, dist_stats, lmid_reference
from collector.diagnostics import build_report, export_json, render_text, run_diagnostics
from collector.linux import LinuxCollector
from collector.macos import MacOSCollector
from collector.pipeline import TelemetryPipeline
from collector.units import LMID_CHANNELS, REGISTRY, UnitNormalizer, convert_scalar
from collector.windows import WindowsCollector
from engine.scoring import SENSORS

N = UnitNormalizer()


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


# ----------------------------------------------------------------------------------------------- fixtures
def write(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def stat_text(user, nice, system, idle, iowait, irq=0, softirq=0, steal=0, running=3):
    return (f"cpu  {user} {nice} {system} {idle} {iowait} {irq} {softirq} {steal} 0 0\ncpu0 1 1 1 1 1 1 1 1 0 0\n"
            f"procs_running {running}\nprocs_blocked 0\n")


MEMINFO = """MemTotal:       16000000 kB
MemFree:         4000000 kB
MemAvailable:    8000000 kB
SwapCached:         1000 kB
Active:          3000000 kB
SwapFree:        2000000 kB
Writeback:           100 kB
Slab:             500000 kB
SUnreclaim:       200000 kB
HardwareCorrupted:     0 kB
HugePages_Rsvd:        2
HugePages_Free:       10
"""


def diskstats(sd_reads, sd_sect_r, sd_ms_r, sd_writes, sd_sect_w, sd_ms_w, ms_io, wms):
    return (f"   8       0 sda {sd_reads} 0 {sd_sect_r} {sd_ms_r} {sd_writes} 0 {sd_sect_w} {sd_ms_w} 0 {ms_io} {wms}\n"
            f"   8       1 sda1 5 0 5 5 5 0 5 5 0 5 5\n   7       0 loop0 99 0 99 99 0 0 0 0 0 0 0\n")


@pytest.fixture
def linux_tree(tmp_path):
    proc, sys_ = tmp_path / "proc", tmp_path / "sys"
    write(proc / "loadavg", "0.50 1.25 2.00 1/100 1234\n")
    write(proc / "stat", stat_text(100, 0, 50, 800, 50))
    write(proc / "meminfo", MEMINFO)
    write(proc / "diskstats", diskstats(100, 2000, 500, 100, 2000, 500, 1000, 4000))
    (sys_ / "block" / "sda").mkdir(parents=True)
    (sys_ / "block" / "loop0").mkdir()
    nic = sys_ / "class" / "net" / "eth0"
    (nic / "device").mkdir(parents=True)
    write(nic / "carrier_down_count", "2")
    (sys_ / "class" / "net" / "lo").mkdir(parents=True)
    hw = sys_ / "class" / "hwmon"
    write(hw / "hwmon0" / "name", "coretemp")
    write(hw / "hwmon0" / "temp1_label", "Package id 0")
    write(hw / "hwmon0" / "temp1_input", "55000")
    write(hw / "hwmon1" / "name", "coretemp")
    write(hw / "hwmon1" / "temp1_label", "Package id 1")
    write(hw / "hwmon1" / "temp1_input", "61500")
    write(hw / "hwmon2" / "name", "jc42")
    write(hw / "hwmon2" / "temp1_input", "38250")
    write(hw / "hwmon3" / "name", "jc42")
    write(hw / "hwmon3" / "temp1_input", "40125")
    rapl = sys_ / "class" / "powercap" / "intel-rapl:0"
    write(rapl / "name", "package-0"); write(rapl / "energy_uj", "10000000"); write(rapl / "max_energy_range_uj", "262143328850")
    write(rapl / "intel-rapl:0:0" / "name", "dram")
    write(rapl / "intel-rapl:0:0" / "energy_uj", "2000000"); write(rapl / "intel-rapl:0:0" / "max_energy_range_uj", "65532610987")
    return proc, sys_


def no_bmc():
    return dict(ipmi=IpmiDcmi(which=lambda x: None), redfish=RedfishPower(env={}))


def make_linux(tree, clock=None, **kw):
    proc, sys_ = tree
    return LinuxCollector(proc_root=proc, sys_root=sys_, clock=clock or Clock(), **{**no_bmc(), **kw}).probe()


class FakePerf:
    def __init__(self, ok=True, values=None):
        self.ok, self.reason, self.values, self.paths = ok, "" if ok else "no pdh", values or {}, []

    def add(self, p):
        self.paths.append(p); return self.ok

    def collect(self):
        pass

    def value(self, p):
        return self.values.get(p)


class FakeHw:
    def __init__(self, sensors=None):
        self.namespace = "root/LibreHardwareMonitor"; self._s = sensors; self.reason = "LibreHardwareMonitor not running"

    def probe(self):
        return bool(self._s)

    def sensors(self):
        return self._s


CpuT = namedtuple("CpuT", "user system idle")
CpuTn = namedtuple("CpuTn", "user system nice idle")
VM = namedtuple("VM", "total available free active")
SW = namedtuple("SW", "total used free")
IOC = namedtuple("IOC", "read_count write_count read_bytes write_bytes read_time write_time")
NS = namedtuple("NS", "isup")


class FakePsutil:
    def __init__(self, nice=False):
        self.nice = nice
        self.io = IOC(0, 0, 0, 0, 0, 0)
        self.up = {"Ethernet": True, "Loopback Pseudo-Interface 1": True}

    def cpu_times_percent(self, interval=None):
        return CpuTn(10.0, 5.0, 1.0, 84.0) if self.nice else CpuT(10.0, 5.0, 85.0)

    def virtual_memory(self):
        return VM(16e9, 8e9, 4e9, 3e9)

    def swap_memory(self):
        return SW(4e9, 1e9, 3e9)

    def net_if_stats(self):
        return {k: NS(v) for k, v in self.up.items()}

    def disk_io_counters(self):
        return self.io


PDH = {r"\Memory\Free & Zero Page List Bytes": 2.0e9, r"\PhysicalDisk(_Total)\% Idle Time": 80.0,
       r"\PhysicalDisk(_Total)\Disk Bytes/sec": 5.0e6, r"\PhysicalDisk(_Total)\Disk Transfers/sec": 250.0,
       r"\PhysicalDisk(_Total)\Avg. Disk sec/Transfer": 0.004, r"\PhysicalDisk(_Total)\Avg. Disk Queue Length": 0.3,
       r"\PhysicalDisk(_Total)\Avg. Disk Bytes/Transfer": 32768.0}


def make_windows(hw=None, perf=None, ps=None, **kw):
    return WindowsCollector(perf=perf or FakePerf(values=dict(PDH)), hwmon=hw or FakeHw(), redfish=RedfishPower(env={}),
                            psutil_mod=ps or FakePsutil(), clock=Clock(), **kw).probe()


# ----------------------------------------------------------------------------------- 1-4 OS detection
@pytest.mark.parametrize("name,expected", [("Windows", "windows"), ("Linux", "linux"), ("Darwin", "macos"),
                                           ("FreeBSD", "other"), ("SunOS", "other")])
def test_os_detection_is_automatic(monkeypatch, name, expected):
    monkeypatch.setattr("platform.system", lambda: name)
    assert detect_os() == expected


@pytest.mark.parametrize("os_name,cls", [("linux", LinuxCollector), ("windows", WindowsCollector), ("macos", MacOSCollector),
                                         ("other", GenericCollector)])
def test_collector_selection_per_os(monkeypatch, os_name, cls, tmp_path):
    kw = {"linux": dict(proc_root=tmp_path, sys_root=tmp_path, **no_bmc()),
          "windows": dict(perf=FakePerf(), hwmon=FakeHw(), redfish=RedfishPower(env={}), psutil_mod=FakePsutil()),
          "macos": dict(psutil_mod=FakePsutil(True), which=lambda x: None),
          "other": {}}[os_name]
    assert isinstance(create_collector(os_name, **kw), cls)
    monkeypatch.setattr("platform.system", lambda: {"linux": "Linux", "windows": "Windows", "macos": "Darwin", "other": "AIX"}[os_name])
    if os_name != "other":
        assert detect_os() == os_name


# ------------------------------------------------------------------------------ 5 availability for 37 channels
def test_schema_matches_engine_and_has_37_unique_channels():
    assert list(REGISTRY) == LMID_CHANNELS or set(REGISTRY) == set(LMID_CHANNELS)
    assert set(LMID_CHANNELS) == set(SENSORS) and len(LMID_CHANNELS) == 37


@pytest.mark.parametrize("factory", ["linux", "windows", "macos"])
def test_availability_reports_every_channel_with_reason(factory, linux_tree):
    col = {"linux": lambda: make_linux(linux_tree), "windows": make_windows,
           "macos": lambda: MacOSCollector(psutil_mod=FakePsutil(True), which=lambda x: None, clock=Clock()).probe()}[factory]()
    rep = col.registry.report()
    assert [r["channel"] for r in rep] == LMID_CHANNELS
    for r in rep:
        assert r["state"] in (COLLECTING, UNAVAILABLE, UNSUPPORTED)           # nothing left unprobed
        assert r["normalized_unit"] and r["raw_unit"]
        if r["state"] == UNSUPPORTED:
            assert r["reason"], f"{r['channel']} unsupported without a reason"
        assert r["supported"] == (r["state"] != UNSUPPORTED)


def test_linux_full_fixture_supports_all_channels_except_bmc_power(linux_tree):
    col = make_linux(linux_tree)
    unsupported = {s.channel for s in col.registry.all() if s.state == UNSUPPORTED}
    assert unsupported == {"hardware_psu_power", "hardware_total_power"}
    assert "BMC" in col.registry.get("hardware_total_power").reason or "ipmitool" in col.registry.get("hardware_total_power").reason


def test_windows_has_no_fake_linux_equivalents():
    col = make_windows()
    for ch in ("cpu_load1", "cpu_load5", "cpu_load15", "runq", "cpu_iowait", "cpu_steal", "cpu_nice", "mem_swap_cached",
               "mem_active", "mem_slab_size", "mem_hugepages_free", "disk_svctm", "hardware_cpu1_temp", "hardware_psu_power"):
        assert col.registry.get(ch).state == UNSUPPORTED, ch
    out = col.collect()
    assert not any(c.startswith("cpu_load") for c in out)
    assert {"cpu_user", "cpu_system", "cpu_not_idle", "mem_free", "disk_bps", "disk_iops", "disk_await", "disk_qu",
            "disk_rq", "disk_util", "mem_available_rate", "mem_swap_free", "nic_down_cnt"} <= set(out)


def test_windows_hardware_monitor_sensors_are_mapped_only_when_present():
    hw = FakeHw([{"Name": "CPU Package", "SensorType": "Temperature", "Value": 61.0, "Identifier": "/intelcpu/0/temperature/0"},
                 {"Name": "CPU Package", "SensorType": "Power", "Value": 45.5, "Identifier": "/intelcpu/0/power/0"},
                 {"Name": "Memory", "SensorType": "Load", "Value": 40.0, "Identifier": "/ram/load/0"}])
    col = make_windows(hw=hw)
    out = col.collect()
    assert out["hardware_cpu1_temp"].value == 61.0 and out["hardware_cpu_power"].value == 45.5
    assert col.registry.get("hardware_mem1_temp").state == UNSUPPORTED
    assert "LibreHardwareMonitor" in col.registry.get("hardware_mem1_temp").reason


def test_windows_pdh_failure_degrades_without_crash():
    col = make_windows(perf=FakePerf(ok=False))
    out = col.collect()
    assert "disk_bps" not in out and col.registry.get("disk_bps").state == UNSUPPORTED and "cpu_user" in out


def test_windows_disk_units_are_converted_from_counters():
    out = make_windows().collect()
    n = {c: N.normalize(c, r.value, r.unit) for c, r in out.items()}
    assert n["disk_util"].value == pytest.approx(20.0)           # 100 - %Idle
    assert n["disk_await"].value == pytest.approx(4.0)           # 0.004 s -> ms
    assert n["disk_bps"].value == 5.0e6 and n["disk_iops"].value == 250.0
    assert n["disk_rq"].value == pytest.approx(64.0)             # 32768 B -> 64 sectors


def test_windows_nic_counts_up_to_down_transitions():
    ps = FakePsutil()
    col = make_windows(ps=ps)
    ps.up["Ethernet"] = False
    assert col.collect()["nic_down_cnt"].value == 1.0
    assert col.collect()["nic_down_cnt"].value == 0.0


def test_macos_reports_real_load_and_unsupported_linuxisms():
    col = MacOSCollector(psutil_mod=FakePsutil(True), which=lambda x: None, clock=Clock()).probe()
    out = col.collect()
    assert {"cpu_load1", "cpu_nice", "mem_active"} <= set(out)
    for ch in ("runq", "cpu_iowait", "cpu_steal", "disk_util", "hardware_cpu1_temp"):
        assert col.registry.get(ch).state == UNSUPPORTED
    assert "root" in col.registry.get("hardware_cpu_power").reason


def test_macos_powermetrics_is_used_only_with_root():
    txt = "CPU Power: 3200 mW\nGPU Power: 10 mW"
    col = MacOSCollector(psutil_mod=FakePsutil(True), which=lambda x: "/usr/bin/powermetrics", geteuid=lambda: 0,
                         runner=lambda cmd: txt, clock=Clock()).probe()
    r = col.collect()["hardware_cpu_power"]
    assert N.normalize("hardware_cpu_power", r.value, r.unit).value == pytest.approx(3.2)  # mW -> W


# ------------------------------------------------------------------------------ Linux parsers on fixtures
def test_linux_values_from_fixture(linux_tree):
    proc, sys_ = linux_tree
    clk = Clock()
    col = make_linux(linux_tree, clk)
    clk.t += 10.0
    write(proc / "stat", stat_text(200, 0, 100, 1600, 100, running=4))          # deltas: u100 s50 idle800 iow50 => total 1000
    write(proc / "diskstats", diskstats(200, 4000, 1500, 100, 2000, 500, 3000, 24000))
    write(sys_ / "class" / "net" / "eth0" / "carrier_down_count", "5")
    write(sys_ / "class" / "powercap" / "intel-rapl:0" / "energy_uj", "60000000")       # +50 J in 10 s = 5 W
    write(sys_ / "class" / "powercap" / "intel-rapl:0" / "intel-rapl:0:0" / "energy_uj", "12000000")  # +10 J = 1 W
    out = col.collect()
    v = {c: N.normalize(c, r.value, r.unit).value for c, r in out.items()}
    assert (v["cpu_load1"], v["cpu_load5"], v["cpu_load15"], v["runq"]) == (0.5, 1.25, 2.0, 4.0)
    assert v["cpu_user"] == pytest.approx(10.0) and v["cpu_system"] == pytest.approx(5.0)
    assert v["cpu_iowait"] == pytest.approx(5.0) and v["cpu_not_idle"] == pytest.approx(20.0)
    assert v["mem_free"] == 4000000 * 1024 and v["mem_active"] == 3000000 * 1024
    assert v["mem_available_rate"] == pytest.approx(0.5) and v["mem_hugepages_free"] == 10
    assert v["disk_bps"] == pytest.approx(2000 * 512 / 10)                       # 1.0 sector... 2000 read sectors /10 s
    assert v["disk_iops"] == pytest.approx(10.0)                                  # 100 reads / 10 s
    assert v["disk_await"] == pytest.approx(10.0)                                 # 1000 ms / 100 ops
    assert v["disk_util"] == pytest.approx(20.0)                                  # 2000 ms busy / 10 s
    assert v["disk_qu"] == pytest.approx(2.0)                                     # 20000 weighted ms / 10 s
    assert v["disk_rq"] == pytest.approx(20.0)                                    # 2000 sectors / 100 ops
    assert v["disk_svctm"] == pytest.approx(20.0)
    assert v["nic_down_cnt"] == 3.0
    assert v["hardware_cpu1_temp"] == 55.0 and v["hardware_cpu2_temp"] == 61.5 and v["hardware_mem1_temp"] == 38.25 and v["hardware_mem2_temp"] == 40.125
    assert v["hardware_cpu_power"] == pytest.approx(5.0) and v["hardware_mem_power"] == pytest.approx(1.0)
    assert "hardware_total_power" not in out and "hardware_psu_power" not in out   # never estimated


def test_linux_loop_and_partition_devices_are_excluded(linux_tree):
    assert make_linux(linux_tree)._disks == ["sda"]


def test_linux_first_sample_is_unavailable_not_zero(linux_tree):
    clk = Clock()
    col = make_linux(linux_tree, clk)
    out = col.collect()    # no time elapsed -> rate channels cannot be computed
    assert "disk_bps" not in out and "cpu_user" not in out and "hardware_cpu_power" not in out
    assert col.registry.get("disk_bps").state == UNAVAILABLE and col.registry.get("cpu_user").state == UNAVAILABLE
    assert out["mem_free"].value == 4000000                  # instantaneous channels are still reported


def test_linux_rapl_wraparound(linux_tree):
    proc, sys_ = linux_tree
    clk = Clock()
    col = make_linux(linux_tree, clk)
    clk.t += 10
    write(sys_ / "class" / "powercap" / "intel-rapl:0" / "energy_uj", "5000000")     # counter wrapped past 262143328850
    out = col.collect()
    assert out["hardware_cpu_power"].value == pytest.approx((5000000 + 262143328850 - 10000000) / 1e6 / 10)


def test_linux_without_sensors_still_works(tmp_path):
    proc, sys_ = tmp_path / "proc", tmp_path / "sys"
    write(proc / "loadavg", "1 1 1 1/1 1\n"); write(proc / "meminfo", "MemTotal: 100 kB\nMemFree: 50 kB\n")
    sys_.mkdir()
    col = make_linux((proc, sys_))
    out = col.collect()
    assert out["cpu_load1"].value == 1.0 and out["mem_free"].value == 50
    assert col.registry.get("hardware_cpu1_temp").state == UNSUPPORTED
    assert col.registry.get("disk_bps").state == UNSUPPORTED


def test_linux_rapl_permission_denied_is_explained(linux_tree, monkeypatch):
    import pathlib
    real = pathlib.Path.read_text

    def deny(self, *a, **k):
        if self.name == "energy_uj":
            raise PermissionError("denied")
        return real(self, *a, **k)
    monkeypatch.setattr(pathlib.Path, "read_text", deny)
    col = make_linux(linux_tree)
    assert col.registry.get("hardware_cpu_power").state == UNSUPPORTED
    assert "root" in col.registry.get("hardware_cpu_power").reason


def test_ipmi_and_redfish_power_sources(linux_tree):
    ipmi = IpmiDcmi(which=lambda x: "/usr/bin/ipmitool", exists=lambda p: True,
                    runner=lambda c: "Instantaneous power reading:  312 Watts\n")
    docs = {"/redfish/v1/Chassis": {"Members": [{"@odata.id": "/redfish/v1/Chassis/1"}]},
            "/redfish/v1/Chassis/1/Power": {"PowerControl": [{"PowerConsumedWatts": 400}],
                                            "PowerSupplies": [{"PowerOutputWatts": 180}, {"PowerOutputWatts": 190}]}}
    rf = RedfishPower(fetch=docs.__getitem__, env={"NOCKTAL_REDFISH_URL": "https://bmc"})
    col = make_linux(linux_tree, ipmi=ipmi, redfish=rf)
    out = col.collect()
    assert out["hardware_total_power"].value == 400 and out["hardware_psu_power"].value == 370   # Redfish wins over IPMI
    col2 = make_linux(linux_tree, ipmi=ipmi)
    assert col2.collect()["hardware_total_power"].value == 312
    assert col2.registry.get("hardware_psu_power").state == UNSUPPORTED


# ------------------------------------------------------------------------------ 6-14 unit normalization
def test_byte_conversion():
    assert N.normalize("mem_free", 1024, "kB").value == 1024 * 1024
    assert N.normalize("mem_free", 2, "GiB").value == 2 * 1024 ** 3
    assert N.normalize("mem_free", 5000, "B").value == 5000
    assert convert_scalar(1, "MiB", "B") == 1048576


def test_temperature_conversion():
    assert N.normalize("hardware_cpu1_temp", 55000, "mC").value == 55.0
    assert N.normalize("hardware_cpu1_temp", 131, "F").value == pytest.approx(55.0)
    assert N.normalize("hardware_cpu1_temp", 328.15, "K").value == pytest.approx(55.0)
    assert N.normalize("hardware_cpu1_temp", 55.0, "C").value == 55.0


def test_percentage_conversion():
    assert N.normalize("cpu_user", 12.5, "percent").value == 12.5
    assert N.normalize("cpu_user", 0.125, "fraction").value == pytest.approx(12.5)
    assert N.normalize("mem_available_rate", 50.0, "percent").value == pytest.approx(0.5)


def test_disk_throughput_and_iops_and_latency_normalization():
    assert N.normalize("disk_bps", 3, "MiB/s").value == 3 * 1024 ** 2
    assert N.normalize("disk_bps", 123456.0, "B/s").value == 123456.0
    assert N.normalize("disk_iops", 250, "ops/s").value == 250 and N.normalize("disk_iops", 250, "ops/s").conversion == "none"
    assert N.normalize("disk_await", 0.004, "s").value == pytest.approx(4.0)
    assert N.normalize("disk_await", 4000, "us").value == pytest.approx(4.0)
    assert N.normalize("disk_rq", 4096, "B").value == 8.0


def test_power_conversion():
    assert N.normalize("hardware_total_power", 250000, "mW").value == 250.0


def test_missing_sensor_is_not_converted_to_zero():
    for raw in (None,):
        n = N.normalize("hardware_cpu1_temp", raw, "mC")
        assert n.status == "missing" and n.value is None
    p = TelemetryPipeline(FakeCol([{}, {}]))
    p.tick(); p.tick()
    assert p.hist == {}


def test_unknown_units_are_not_silently_converted():
    n = N.normalize("mem_free", 1234, "furlongs")
    assert n.status == "unknown_unit" and n.value is None and "no known conversion" in n.note
    n = N.normalize("mem_free", 1234, None)
    assert n.status == "unknown_unit" and n.value is None
    assert N.normalize("not_a_channel", 1, "B").status == "unknown_unit"
    assert convert_scalar(1.0, "B", "C") is None


@pytest.mark.parametrize("ch,val,unit,status", [
    ("cpu_user", float("nan"), "percent", "invalid"), ("cpu_user", float("inf"), "percent", "invalid"),
    ("cpu_user", "abc", "percent", "invalid"), ("cpu_user", 140.0, "percent", "impossible"),
    ("cpu_user", -3.0, "percent", "impossible"), ("mem_free", -1, "B", "impossible"),
    ("mem_available_rate", 1.7, "fraction", "impossible"), ("hardware_cpu1_temp", 900, "C", "impossible"),
    ("hardware_cpu1_temp", -300, "C", "impossible")])
def test_invalid_measurements_are_detected_and_never_clipped(ch, val, unit, status):
    n = N.normalize(ch, val, unit)
    assert n.status == status and n.value is None


def test_legitimate_values_are_not_clipped_and_keep_precision():
    assert N.normalize("cpu_user", 100.0, "percent").value == 100.0
    assert N.normalize("mem_hardware_corrupted", 12345678901.0, "B").value == 12345678901.0
    assert N.normalize("cpu_steal", 1.234567891234e-7, "percent").value == 1.234567891234e-7


def test_normalization_does_not_apply_twice():
    first = N.normalize("mem_free", 1024, "kB")
    again = N.normalize("mem_free", first.value, "kB", already_normalized=True)
    assert first.value == 1048576 and again.value == 1048576 and "already normalized" in again.conversion
    # via the pipeline: values stored in history are never fed back through a conversion
    p = TelemetryPipeline(FakeCol([{"mem_free": Reading(1024, "kB")}] * 3))
    for _ in range(3):
        p.tick()
    assert list(p.hist["mem_free"]) == [1048576.0] * 3


def test_unverified_units_apply_no_model_side_conversion_and_are_reported():
    assert not any(s.lmid_verified for s in REGISTRY.values())      # nothing is claimed verified
    n = N.normalize("mem_free", 1024, "kB")
    assert n.model_value is None and n.lmid_verified is False
    # the verified path exists and works only when a spec is explicitly marked verified
    from dataclasses import replace
    reg = dict(REGISTRY); reg["mem_free"] = replace(REGISTRY["mem_free"], lmid_unit="GiB", lmid_verified=True)
    assert UnitNormalizer(reg).normalize("mem_free", 2 * 1024 ** 3, "B").model_value == pytest.approx(2.0)


def test_verified_unit_registry_conversion_when_marked_verified():
    from dataclasses import replace
    spec = replace(REGISTRY["disk_bps"], canonical_unit="B/s", lmid_unit="B/s", lmid_verified=True)
    assert spec.model_conversion() == (1.0, 0.0)
    spec = replace(REGISTRY["hardware_cpu1_temp"], lmid_unit="C", lmid_verified=True)
    assert UnitNormalizer({**REGISTRY, "hardware_cpu1_temp": spec}).normalize("hardware_cpu1_temp", 40000, "mC").model_value == 40.0
    spec2 = replace(REGISTRY["hardware_cpu1_temp"], lmid_unit="F", lmid_verified=True)
    assert spec2.model_conversion() is None            # no C->F relation registered: never guess


# ------------------------------------------------------------------------------ 15 rolling history, pipeline
class FakeCol(BaseCollector):
    os_family, os_label = "fake", "Fake OS"

    def __init__(self, rows):
        super().__init__()
        self.rows, self.i = rows, 0

    def _probe(self):
        pass

    def _read(self, out):
        out.update(self.rows[min(self.i, len(self.rows) - 1)])
        self.i += 1


def test_rolling_history_keeps_only_the_latest_readings():
    p = TelemetryPipeline(FakeCol([{"cpu_user": Reading(float(i), "percent")} for i in range(30)]), keep=10)
    for _ in range(30):
        p.tick()
    assert list(p.hist["cpu_user"]) == [float(i) for i in range(20, 30)]
    from collector.pipeline import KEEP
    assert KEEP == 1440                                              # 24 h at 60 s


def test_invalid_reading_is_logged_not_stored():
    p = TelemetryPipeline(FakeCol([{"cpu_user": Reading(500.0, "percent"), "cpu_system": Reading(3.0, "percent")}]))
    p.tick()
    assert "cpu_user" not in p.hist and p.hist["cpu_system"] and p.rejected[0]["status"] == "impossible"


def test_manual_scale_override_is_applied_after_normalization_once():
    p = TelemetryPipeline(FakeCol([{"mem_free": Reading(1024, "kB")}]), scale={"mem_free": 1e-9})
    p.tick()
    assert p.hist["mem_free"][0] == pytest.approx(1024 * 1024 * 1e-9)


# ------------------------------------------------------------------------------ diagnostics
def test_diagnostics_report_content_and_json_export(linux_tree, tmp_path):
    proc, sys_ = linux_tree
    clk = Clock()
    pipe = TelemetryPipeline(make_linux(linux_tree, clk))
    clk.t += 10
    write(proc / "stat", stat_text(200, 0, 100, 1600, 100))
    pipe.tick()
    rep = build_report(pipe, "host-x")
    s = rep["summary"]
    assert rep["host"]["hostname"] == "host-x" and rep["host"]["os_family"] == "linux"
    assert len(rep["channels"]) == 37 and s["total_channels"] == 37
    assert s["collecting"] + s["temporarily_unavailable"] + s["unsupported"] == 37
    assert s["unit_verified_channels"] == 0 and s["unit_unverified_channels"] == 37
    assert "not validated" in " ".join(rep["warnings"]) and "none" in s["model_compatibility_claim"]
    mem = next(c for c in rep["channels"] if c["channel"] == "mem_free")
    assert mem["raw_unit"] == "kB" and mem["normalized_unit"] == "B" and mem["conversion"] == "kB -> B"
    assert mem["lmid_unit_verified"] is False and "UNVERIFIED" in mem["unit_status"] and mem["model_input_value"] is None
    assert s["coverage_percent"] == round(100 * s["collecting"] / 37, 1)
    txt = render_text(rep)
    assert "UNVERIFIED" in txt and "LMID channel coverage" in txt and "hardware_total_power" in txt
    out = tmp_path / "r.json"
    export_json(rep, str(out))
    assert json.loads(out.read_text())["summary"]["total_channels"] == 37


def test_diagnostics_runs_without_console_or_sleeping(linux_tree):
    pipe = TelemetryPipeline(make_linux(linux_tree))
    rep = run_diagnostics(pipe, samples=2, interval=0, sleep=lambda s: None)
    assert rep["summary"]["total_channels"] == 37


def test_diagnostics_flags_inconsistent_channels():
    p = TelemetryPipeline(FakeCol([{"cpu_user": Reading(60.0, "percent"), "cpu_system": Reading(30.0, "percent"),
                                    "cpu_not_idle": Reading(20.0, "percent")}]))
    p.tick()
    assert any("exceeds cpu_not_idle" in w for w in build_report(p)["warnings"])


def test_agent_cli_diagnostics_exports_json(monkeypatch, tmp_path, capsys, linux_tree):
    import agent
    monkeypatch.setattr(agent, "create_collector", lambda *a, **k: make_linux(linux_tree))
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)
    out = tmp_path / "d.json"
    assert agent.main(["--diagnostics", "--json", str(out)]) == 0
    assert "Unit verification: 0/37" in capsys.readouterr().out
    assert json.loads(out.read_text())["host"]["os_family"] == "linux"


# ------------------------------------------------------------------------------ comparison utility
def test_classify_distinguishes_unit_mismatch_from_natural_difference():
    ref = dist_stats(np.random.default_rng(0).uniform(0.5, 2.0, 500))                    # LMID in "GiB-like" scale
    gib = dist_stats(np.random.default_rng(1).uniform(0.5, 2.0, 100) * 1024 ** 3)        # same data in bytes
    r = classify(gib, ref)
    assert r["verdict"] == "possible_unit_mismatch" and "1024^3" in r["factor"]
    assert classify(dist_stats(np.array([0.7, 1.0, 1.1, 1.3, 1.6])), ref)["verdict"] == "consistent"
    assert classify(dist_stats(np.array([5., 6, 7, 8, 9])), ref)["verdict"] in ("natural_difference", "moderate_gap")
    odd = classify(dist_stats(np.array([3e4, 3.1e4, 3.2e4, 3.3e4, 3.4e4])), ref)
    assert odd["verdict"] == "large_scale_gap"            # far away but not a known factor: not called a unit mismatch
    assert classify(None, ref)["verdict"] == "insufficient_data"
    assert classify(dist_stats(np.arange(10.0)), None)["verdict"] == "no_reference"


def test_compare_reads_multiple_shards_and_never_modifies_values(tmp_path):
    import pandas as pd
    rng = np.random.default_rng(3)
    for k in (1, 2, 3):
        rows = [{"cpu_user": ",".join(f"{v:.3f}" for v in rng.normal(20, 3, 60)),
                 "mem_free": ",".join(f"{v:.3f}" for v in rng.uniform(1, 2, 60))} for _ in range(40)]
        pd.DataFrame(rows).to_parquet(tmp_path / f"{k}.parquet")
    p = TelemetryPipeline(FakeCol([{"cpu_user": Reading(21.0 + i % 3, "percent"),
                                    "mem_free": Reading((1.5 + i % 2 * .1) * 1024 ** 3, "B")} for i in range(12)]))
    for _ in range(12):
        p.tick()
    before = {k: list(v) for k, v in p.hist.items()}
    res = compare_pipeline(p, str(tmp_path), rows_per_shard=20, max_shards=3)
    assert len(res["shards_used"]) == 3 and res["rows_used"] == 60
    byc = {r["channel"]: r for r in res["channels"]}
    assert byc["cpu_user"]["verdict"] == "consistent" and byc["mem_free"]["verdict"] == "possible_unit_mismatch"
    assert byc["mem_free"]["lmid"]["p95"] > byc["mem_free"]["lmid"]["p5"]
    assert {k: list(v) for k, v in p.hist.items()} == before


# ------------------------------------------------------------------------------ 16-17 console compatibility
class TwelveChannels(BaseCollector):
    os_family, os_label = "fake", "Fake"
    CH = ["cpu_load1", "cpu_load5", "cpu_load15", "cpu_user", "cpu_system", "cpu_not_idle", "mem_free",
          "mem_available_rate", "mem_swap_free", "disk_bps", "disk_iops", "disk_util"]

    def _probe(self):
        pass

    def _read(self, out):
        for i, c in enumerate(self.CH):
            u = REGISTRY[c].source_unit
            self.put(out, c, {"B": 4e9, "B/s": 2e6, "percent": 10.0, "fraction": 0.4}.get(u, 1.0) + self.calls * 0.01 + i * 0.001, u)
        self.calls += 1
    calls = 0


def test_console_accepts_real_server_telemetry_over_http(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(app_module, "REGISTRY_FILE", tmp_path / "servers.json")
    pipe = TelemetryPipeline(TwelveChannels())
    for _ in range(6):
        pipe.tick()
    assert pipe.ready()
    sample = pipe.sample("real-host")
    assert set(sample) >= {"hostname", "timestamp", "sensors", "input_ids", "input_time_diff"}
    assert all(k in SENSORS and all(isinstance(x, float) for x in v) for k, v in sample["sensors"].items())
    with TestClient(app_module.app) as client:
        reg = client.post("/api/servers", json={"name": "real-node"}).json()
        r = client.post(f"/api/ingest/{reg['token']}", json=sample)           # bare sample, as agent.py sends it
        assert r.status_code == 200 and r.json()["accepted"] is True
        assert client.post("/api/ingest/WRONG", json=sample).status_code == 401
        few = dict(sample, sensors={k: v for k, v in list(sample["sensors"].items())[:5]})
        assert client.post(f"/api/ingest/{reg['token']}", json=few).status_code == 422   # 10-channel minimum still enforced
        short = dict(sample, sensors={k: v[:3] for k, v in sample["sensors"].items()})
        assert client.post(f"/api/ingest/{reg['token']}", json=short).status_code == 422  # 5-readings minimum still enforced
        with client.websocket_connect("/ws/agent") as ws:
            ws.send_json({"type": "hello", "token": reg["token"], "hostname": "real-host"})
            assert ws.receive_json()["type"] == "welcome"
            ws.send_json({"type": "sample", "sample": sample})
            assert ws.receive_json()["accepted"] is True


def test_agent_post_helper_hits_ingest_endpoint(monkeypatch):
    import agent
    seen = {}

    class R:
        status = 200
        def read(self): return b"{}"
        def __enter__(self): return self
        def __exit__(self, *a): pass
    monkeypatch.setattr(agent.urllib.request, "urlopen", lambda req, timeout=0: seen.update(url=req.full_url, body=req.data) or R())
    agent.post("http://c:8800/", "TOK", {"sensors": {}})
    assert seen["url"] == "http://c:8800/api/ingest/TOK" and json.loads(seen["body"]) == {"sensors": {}}


def test_legacy_collector_interface_still_works(linux_tree):
    import agent
    c = agent.Collector({"mem_free": 1.0}, collector=make_linux(linux_tree))
    c.tick()
    assert "sensors" in c.sample("h") and c.sample("h")["input_ids"] == ""
