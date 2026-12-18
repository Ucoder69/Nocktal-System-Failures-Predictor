"""Optional out-of-band power sources: IPMI DCMI (ipmitool) and Redfish. Both are opt-in and never required."""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import ssl
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional


class IpmiDcmi:
    """`ipmitool dcmi power reading` -> whole-system power in watts. Needs ipmitool, an IPMI device and usually root."""

    def __init__(self, runner: Optional[Callable[[list], str]] = None, which=shutil.which, exists=os.path.exists,
                 min_interval: float = 30.0, clock=time.monotonic):
        self._run = runner or self._default_run
        self.which, self.exists, self.min_interval, self.clock = which, exists, min_interval, clock
        self._last_t = None
        self._last_v = None
        self.reason = ""

    @staticmethod
    def _default_run(cmd):
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True).stdout

    def probe(self) -> bool:
        if not self.which("ipmitool"):
            self.reason = "ipmitool is not installed"
            return False
        if not any(self.exists(p) for p in ("/dev/ipmi0", "/dev/ipmi/0", "/dev/ipmidev/0")):
            self.reason = "no IPMI device node (/dev/ipmi0): no BMC or ipmi_devintf/ipmi_si not loaded"
            return False
        try:
            self.read()
            return True
        except PermissionError:
            self.reason = "IPMI device not readable (run as root)"
        except Exception as e:  # noqa: BLE001
            self.reason = f"ipmitool dcmi power reading failed: {str(e)[:120]}"
        return False

    def read(self) -> float:
        now = self.clock()
        if self._last_t is not None and now - self._last_t < self.min_interval and self._last_v is not None:
            return self._last_v  # rate-limit the subprocess; a cached value is a real recent reading
        try:
            text = self._run(["ipmitool", "dcmi", "power", "reading"])
        except subprocess.CalledProcessError as e:
            raise RuntimeError((e.stderr or str(e)).strip()) from e
        m = re.search(r"Instantaneous power reading:\s+([0-9.]+)\s*Watts", text, re.I)
        if not m:
            raise RuntimeError("no 'Instantaneous power reading' in ipmitool output")
        self._last_t, self._last_v = now, float(m.group(1))
        return self._last_v


class RedfishPower:
    """Redfish /Chassis/*/Power. Enabled only when NOCKTAL_REDFISH_URL is set (plus optional _USER / _PASSWORD / _INSECURE)."""

    def __init__(self, fetch: Optional[Callable[[str], dict]] = None, env=None, min_interval: float = 30.0, clock=time.monotonic):
        env = os.environ if env is None else env
        self.base = (env.get("NOCKTAL_REDFISH_URL") or "").rstrip("/")
        self.user, self.pw = env.get("NOCKTAL_REDFISH_USER", ""), env.get("NOCKTAL_REDFISH_PASSWORD", "")
        self.insecure = env.get("NOCKTAL_REDFISH_INSECURE", "") == "1"
        self._fetch = fetch or self._http
        self.min_interval, self.clock = min_interval, clock
        self._cache = None
        self._t = None
        self.reason = ""

    @property
    def configured(self) -> bool:
        return bool(self.base)

    def _http(self, path: str) -> dict:
        req = urllib.request.Request(self.base + path, headers={"Accept": "application/json"})
        if self.user:
            req.add_header("Authorization", "Basic " + base64.b64encode(f"{self.user}:{self.pw}".encode()).decode())
        ctx = ssl._create_unverified_context() if self.insecure else None
        with urllib.request.urlopen(req, timeout=10, context=ctx) as r:
            return json.loads(r.read().decode())

    def probe(self) -> bool:
        if not self.configured:
            self.reason = "NOCKTAL_REDFISH_URL is not set"
            return False
        try:
            self.read()
            return True
        except Exception as e:  # noqa: BLE001
            self.reason = f"Redfish query failed: {str(e)[:120]}"
            return False

    def read(self) -> dict:
        """-> {'total': watts|None, 'psu': watts|None} (None = the BMC did not report that quantity)."""
        now = self.clock()
        if self._cache is not None and self._t is not None and now - self._t < self.min_interval:
            return self._cache
        members = self._fetch("/redfish/v1/Chassis").get("Members", [])
        total = psu = None
        for m in members:
            p = self._fetch(m["@odata.id"].rstrip("/") + "/Power")
            pc = (p.get("PowerControl") or [{}])[0].get("PowerConsumedWatts")
            if isinstance(pc, (int, float)) and total is None:
                total = float(pc)
            outs = [s.get("PowerOutputWatts", s.get("LastPowerOutputWatts")) for s in p.get("PowerSupplies", [])]
            outs = [float(o) for o in outs if isinstance(o, (int, float))]
            if outs and psu is None:
                psu = sum(outs)
        self._cache, self._t = {"total": total, "psu": psu}, now
        return self._cache
