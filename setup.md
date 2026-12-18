# Setup guide

Every command is PowerShell, run from the project root (the folder with `src` and `gui`) unless it says otherwise. Python 3.9 or newer; the guide was written for 3.13.

## 0. Install

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r gui\requirements.txt
```

## 1. Download the data (recommended: at least 30 shards)

Source: Alibaba LMID (`AliyunECSAlgos/LMID`, licence CC-BY-NC-SA-4.0, non-commercial). Each shard is 0.75-1.0 GB, so 30 shards need about 25-30 GB of disk and a long download on a slow connection. It is safe to stop and run again.

```powershell
python -m pip install -U huggingface_hub
1..30 | ForEach-Object { hf download AliyunECSAlgos/LMID "open_train/$_.parquet" --repo-type dataset --local-dir .\LMID }
```

More shards means more failing servers to learn from: 3 shards gave 82, 6 gave 185, 30 gave about 980. Check one shard: `python lmid_check.py LMID\open_train\1.parquet`.

## 2. Train the model (recommended: shards 1-24)

```powershell
python -m src.lmid_cli train --data LMID/open_train --shards 1-24
```

The first run reads the shards and caches their features in `lmid_feats\` (slow, tens of minutes); later runs reuse the cache. It prints the cross-validated score, then writes:

| File | What it is |
|---|---|
| `outputs\lmid_bundle.joblib` | the model, its alert thresholds and feature list |
| `outputs\lmid_metrics.json` | validation numbers and thresholds |
| `outputs\lmid_feature_importance.csv` | which features matter most |

Any range works: `--shards 1-30`, `--shards 1-6`, `--shards 1 2 3`. For the final model use every shard you have (`--shards 1-30`).

## 3. Test the model on data it never saw

**Do not use "train on 1-24, test on 25-30".** The same servers appear in several shards (14,878 servers were in both 1-24 and 25-30), so that test is not independent, and removing the overlap leaves a small, skewed sample. Hold out servers instead:

```powershell
python -m src.lmid_cli holdout --data LMID/open_train --shards 1-30 --by-server 0.2
```

This trains on 80 % of the servers (thresholds come only from their own cross-validation) and scores the other 20 % once. No server is on both sides. It writes `outputs\lmid_holdout_by_server.json`, which the web UI shows in its "How much to trust a flag" table. Measured on our data (196 held-out failing servers): ROC-AUC 0.88, a WARNING flag is right about 10 % of the time and catches 60 % of failures, a HIGH alert is right about 26 % and catches 42 %.

The hold-out model is for measuring only. Run step 2 afterwards (all shards) to produce the model you actually use.

Score a shard into a report (optional): `python -m src.lmid_cli score --input LMID/open_train/6.parquet --max-servers 500` writes `outputs\server_risk_report.json`.

## 4. Start the web UI

```powershell
cd gui
python run.py
```

Open http://127.0.0.1:8800. It loads the model from `..\outputs\` (or from the folder in `$env:LMID_MODEL_DIR`). If a model has no SHUTDOWN level the UI shows Steady, Watch and Alert only. After retraining, restart `run.py`.

## 5. Add a real server on this same machine (not remote)

1. In the UI choose **Add server**, name it, and copy the token.
2. In a second PowerShell window (project root, venv active):

```powershell
python -m pip install psutil
cd gui
python agent.py --token PASTE_TOKEN_HERE
```

The agent reads a value every 60 s and keeps the last 24 hours. The console needs at least 5 readings per channel, so the first score appears after about 5 minutes. For a quick demo use `--interval 2` (a score after about 10 s; scores from such short histories are only a demonstration).

What the machine must provide: Python with `psutil`, and a network path to the console (here `127.0.0.1`). Nothing else is installed on the server.

**Read this before trusting a score.** The model was trained on Alibaba's 37 channels plus an exception log. The agent supplies as many of them as the OS and hardware expose (section 5b: about 28 on a typical Linux host, 13 on stock Windows, more where temperature and power sensors are reachable). It supplies no exception log, and the exception log was the strongest signal (ROC 0.80 on its own). The units of Alibaba's channels are not documented and none is marked verified. So the pipeline works, but the score for your own machine has **not been validated** and should not be read as a real failure prediction. To check units against the data you downloaded:

```powershell
python agent.py --dry-run --compare ..\LMID\open_train
```

This now compares whole distributions, flags channels that may have a different unit and never changes a value; see section 5b.

## 5b. What the agent collects, units, and diagnostics

### Automatic OS detection
`agent.py` calls `platform.system()` and picks the collector itself: `LinuxCollector`, `WindowsCollector`, `MacOSCollector`, or a minimal fallback for other systems. Nothing has to be selected by hand. Each collector is probed once at start-up (which interfaces exist, which need privileges) and then reused, so no subprocess is started on every interval. The default interval is 60 s (`--interval`) and each channel keeps up to 1440 readings (24 h at the default).

The agent is now `agent.py` **plus the `collector\` folder**. Copy both to a remote server.

### Channel availability (all 37 LMID channels)
Legend: **Y** collected from OS interfaces, **P** needs optional hardware/privilege (collected when present, otherwise reported unsupported with the reason), **-** not available on that OS (no equivalent with the same meaning; never emulated).

| Channel | Linux | Windows | macOS |
|---|---|---|---|
| cpu_load1 / cpu_load5 / cpu_load15 | Y `/proc/loadavg` | - no load average on Windows | Y `getloadavg` |
| runq | Y `procs_running` | - Processor Queue Length counts waiting threads only | - |
| cpu_not_idle, cpu_user, cpu_system | Y `/proc/stat` deltas | Y psutil | Y psutil |
| cpu_nice | Y | - | Y |
| cpu_iowait | Y | - | - |
| cpu_steal | Y (0 on bare metal) | - | - |
| nic_down_cnt | Y `carrier_down_count` (kernel 4.7+) | Y up->down transitions seen between samples (can miss short flaps) | same as Windows |
| mem_free | Y `MemFree` | Y PDH `Free & Zero Page List Bytes` | Y psutil |
| mem_available_rate | Y `MemAvailable/MemTotal` | Y psutil | Y psutil |
| mem_swap_cached | Y | - | - |
| mem_swap_free | Y | Y page file | Y |
| mem_active | Y | - | Y |
| mem_writeback, mem_slab_size, mem_sunreclaim | Y | - | - |
| mem_hardware_corrupted | P kernel with `CONFIG_MEMORY_FAILURE` | - (WHEA is the exception log) | - |
| mem_hugepages_free / _rsvd | Y | - | - |
| disk_util | Y `/proc/diskstats` | Y PDH `100 - % Idle Time` | - |
| disk_bps, disk_iops | Y | Y PDH | Y psutil deltas |
| disk_await | Y | Y PDH `Avg. Disk sec/Transfer` | Y psutil deltas |
| disk_qu | Y | Y PDH `Avg. Disk Queue Length` | - |
| disk_rq | Y sectors per request | Y PDH `Avg. Disk Bytes/Transfer` | Y |
| disk_svctm | Y | - (no pure service-time counter) | - |
| hardware_cpu_power | P RAPL `energy_uj` (root on kernel 5.10+) | P LibreHardwareMonitor running | P Apple Silicon, `powermetrics` as root |
| hardware_mem_power | P RAPL DRAM domain | P LibreHardwareMonitor | - |
| hardware_psu_power | P Redfish (`NOCKTAL_REDFISH_URL`) | P Redfish | - |
| hardware_total_power | P IPMI DCMI (`ipmitool`, root) or Redfish | P Redfish | - |
| hardware_cpu1_temp, hardware_cpu2_temp | P hwmon `coretemp` / `k10temp` (cpu2: dual socket) | P LibreHardwareMonitor | - |
| hardware_mem1_temp, hardware_mem2_temp | P hwmon DIMM sensors (`jc42`, `spd5118`) | P LibreHardwareMonitor DIMM sensors | - |

Typical coverage with no extra hardware access: Linux about 28-29 of 37, macOS 16, Windows 13. Virtual machines normally lack temperature, power and often disk or NIC details. The console needs at least 10 channels with 5 or more readings.

**What is never done:** a missing sensor is never sent as 0, never estimated from another metric (CPU+DRAM power is not "total power", a thermal zone that is not tied to the CPU is not a CPU temperature, CPU utilisation is not a load average) and never copied from the other OS's definition. Unavailable channels are simply absent from `sensors`.

### Optional dependencies and privileges
| Purpose | What | Needs admin/root? |
|---|---|---|
| Everything on Windows/macOS | `pip install psutil` (Linux works without it) | no |
| Windows counters | built-in PDH, loaded with `ctypes` | no |
| Windows temperatures and CPU/DRAM power | LibreHardwareMonitor (or OpenHardwareMonitor) running; Nocktal reads its WMI sensors via PowerShell at most every 30 s | LibreHardwareMonitor needs administrator rights, Nocktal does not |
| Linux CPU/DRAM power | RAPL under `/sys/class/powercap` | root on kernel 5.10+ |
| Linux whole-system power | `ipmitool` and an IPMI device (`/dev/ipmi0`), polled at most every 30 s | usually root |
| Whole-system and PSU power on any OS | Redfish BMC: set `NOCKTAL_REDFISH_URL`, optionally `NOCKTAL_REDFISH_USER`, `NOCKTAL_REDFISH_PASSWORD`, `NOCKTAL_REDFISH_INSECURE=1` | credentials for the BMC |
| macOS CPU power | `sudo` and `powermetrics` (Apple Silicon) | root |

### Units: what is known and what is not
Every reading carries its source unit (for example `kB` from `/proc/meminfo`, `s` from a Windows latency counter, `mC` from hwmon). One central `UnitNormalizer` (`gui/collector/units.py`) converts it exactly once to the channel's canonical unit and checks it:

| Canonical unit | Channels |
|---|---|
| bytes (B) | all `mem_*` sizes except hugepages |
| pages | `mem_hugepages_*` |
| fraction 0-1 | `mem_available_rate` |
| percent 0-100 | `cpu_*` percentages, `disk_util` |
| B/s, ops/s | `disk_bps`, `disk_iops` |
| ms | `disk_await`, `disk_svctm` |
| sectors (512 B) | `disk_rq` |
| count | `runq`, `disk_qu`, `nic_down_cnt` |
| load | `cpu_load*` |
| W, degrees C | `hardware_*_power`, `hardware_*_temp` |

These are the plain base units; they are the same units the old agent sent, so existing Linux and Windows installations keep sending the same numbers.

Invalid readings (NaN, infinity, non-numeric) and impossible readings (percent above 100, negative memory, a 900 degree CPU, `mem_available_rate` above 1) are rejected, logged in the diagnostics and not stored. They are never clipped. Unknown units are never converted. A value that already went through the normalizer is not converted again.

**The LMID training units are not documented, and no LMID shard was available when this was implemented, so no channel is marked verified.** `lmid_verified` is `False` for all 37 channels in the registry. The registry lists a hypothesis for some channels (for example `disk_rq` as the old `iostat` `avgrq-sz` in sectors) and the evidence behind it, but a hypothesis is never used to rescale a value. A model-side conversion is applied only to a channel whose LMID unit is marked verified, and that needs documentation or a confirmed analysis of the training data; set `lmid_unit`, `lmid_verified=True` and `evidence` in `collector/units.py` once you have it.

Practical consequence: the console receives the canonical units above. For channels whose LMID unit differs (the model's split points for `mem_free` look like gigabytes, for `disk_bps` like MB/s or GB/s) the score is not meaningful. Do not read a score for a real server as validated.

### Diagnostics (no console needed)
```powershell
cd gui
python agent.py --diagnostics                         # 3 readings, 2 s apart, prints the report
python agent.py --diagnostics --json report.json      # also writes the report as JSON
python agent.py --diagnostics --diag-samples 5 --diag-interval 5
```
```bash
cd gui && python3 agent.py --diagnostics --json /tmp/nocktal-report.json
sudo python3 agent.py --diagnostics        # to see what root unlocks (RAPL, IPMI)
```
The report shows OS and version, hostname, sensor sources, all 37 channels with state (`collecting`, `unavailable` = supported but no reading right now, `unsupported` = this OS/hardware/permission does not provide it), source, dependency, raw and normalized unit, raw and normalized value, the conversion applied, unit-verification status, the reason for any gap, rejected readings, the number of available channels and the coverage percentage. The JSON file has the same content plus per-channel evidence text.

### Comparing with LMID data
```powershell
python agent.py --dry-run --compare ..\LMID\open_train            # a folder: several shards are sampled
python agent.py --dry-run --compare ..\LMID\open_train\1.parquet  # or one shard
```
Up to 6 evenly spaced shards and 300 random rows each are pooled. For every channel the report compares min, 5th percentile, median, 95th percentile, max and spread. Verdicts: `consistent` (median inside LMID's 5-95% band, which still is not proof of a matching unit), `natural_difference`/`moderate_gap` (under about 30x, normal hardware and workload variation), `large_scale_gap` (far away but not a known unit factor), `possible_unit_mismatch` (far away and close to a unit factor such as 1e3, 1e6, 1024^3, 100 or 512; decimal and binary factors cannot be told apart), `insufficient_data`. **Nothing is ever rescaled automatically.** Treat a flagged channel as a question to answer from documentation, not as a conversion to apply. `--scale CHANNEL=FACTOR` still exists as an explicit manual override applied after normalization; it is unverified by definition.

### How to read the unit warnings
- `UNVERIFIED` next to a channel: the LMID training unit is not established; no model-side conversion was applied; the channel is excluded from any claim of unit compatibility.
- `Unit verification: 0/37` and the warning at the bottom: the whole real-server score is unvalidated. More channels do not change that.
- `possible_unit_mismatch` / `large_scale_gap`: a scale gap was found; see the verdict text and decide from documentation.
- `invalid` / `impossible` rejected readings: check the sensor source (driver bug, wrong unit from a third-party tool).

## 6. Test with simulated servers

```powershell
cd gui
python simulator.py
```

Open http://127.0.0.1:8801, paste a token from **Add server**, press **Connect** and **Play**. Pick a fault (exception storm, memory, thermal, power, disk, network, shutdown precursor) and a day/hour window. The simulator only generates telemetry; the console shows the scores. Simulated faults are invented inputs, so they may or may not raise the score.

## 7. Add a remote server

On the machine that runs the console:

```powershell
$env:LMID_BIND_HOST = "0.0.0.0"
cd gui
python run.py
```

Allow the port in the firewall (PowerShell as administrator):

```powershell
New-NetFirewallRule -DisplayName "Nocktal console" -Direction Inbound -Protocol TCP -LocalPort 8800 -Action Allow
```

Find its address with `ipconfig`. In the UI choose **Add server** and copy the token.

On the remote server, copy `gui\agent.py` and the `gui\collector\` folder and run:

```powershell
python -m pip install psutil
python agent.py --token PASTE_TOKEN_HERE --url http://CONSOLE_IP:8800
```

On Linux use `python3 -m pip install psutil` and `python3 agent.py ...`; to keep it running, use a systemd service or `nohup python3 agent.py ... &`. Linux supplies far more channels than Windows (see the table in 5b). The console has no login and no TLS: use it only on a trusted network or behind a VPN or reverse proxy. Anyone who knows a token can send data for that server.

The same notes about missing channels and unvalidated units apply to remote servers.

## 8. Send your own data format

Any collector can `POST http://CONSOLE:8800/api/ingest/TOKEN` with:

```json
{"hostname": "srv01", "timestamp": "2026-12-18T10:00:00Z",
 "sensors": {"cpu_load1": [1.4, 1.5, 1.3], "mem_free": [8.1, 8.0, 8.2]},
 "input_ids": "17-46 17-41", "input_time_diff": "50 55"}
```

`sensors` maps LMID channel names (`SENSORS` in `src/lmid.py`) to lists of recent readings. At least 10 channels with 5 or more readings each are required, otherwise the console answers HTTP 422. `input_ids` and `input_time_diff` are the optional exception-log codes and their time gaps.

## 9. What to keep after training

| Need | Keep |
|---|---|
| Run the web UI and the agents | `outputs\lmid_bundle.joblib`, `outputs\lmid_metrics.json`, optionally `outputs\lmid_holdout_by_server.json` |
| Retrain or re-run the hold-out on the same shards | also `lmid_feats\`; the raw `LMID\` shards are not needed (the code falls back to the cache) |
| Score a shard with `score --input`, add new shards, or change the features | the raw `LMID\` data |

So after the final training you can delete `LMID\` and keep `outputs\` and `lmid_feats\`. Keep `lmid_feats\` if you may retrain; it is much smaller than the raw data. If you change the feature code, delete `lmid_feats\` so it is rebuilt.

## 10. Tests

```powershell
cd gui
python -m pytest -q
```

84 tests cover scoring, ingestion, authentication, simulator and scheduler, plus OS detection, the Linux/Windows/macOS collectors (against mocked `/proc`, `/sys`, PDH and hardware monitors), unit conversion and rejection rules, diagnostics and the LMID comparison. They need no real sensors.

## 11. Quick reference

| Goal | Command |
|---|---|
| Train | `python -m src.lmid_cli train --data LMID/open_train --shards 1-30` |
| Measure | `python -m src.lmid_cli holdout --data LMID/open_train --shards 1-30 --by-server 0.2` |
| Score a shard | `python -m src.lmid_cli score --input LMID/open_train/6.parquet` |
| Console | `cd gui; python run.py` |
| Simulator | `cd gui; python simulator.py` |
| Agent (this machine) | `cd gui; python agent.py --token TOKEN` |
| Sensor diagnostics | `cd gui; python agent.py --diagnostics --json report.json` |
| Agent (remote) | `python agent.py --token TOKEN --url http://CONSOLE_IP:8800` |
