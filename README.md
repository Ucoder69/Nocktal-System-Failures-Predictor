# Nocktal — Server Failure Prediction

Nocktal is a server-monitoring and failure-risk prediction system. It analyses a server's preceding day of telemetry and estimates the risk of a server failure within approximately **72 hours**. It combines a LightGBM model, an OS-aware telemetry agent, a multi-server web console, signal-group explanations and a fleet simulator.

- **Repository:** https://github.com/Ucoder69/Nocktal-System-Failures-Predictor/
- **Training dataset:** [Alibaba LMID on Hugging Face](https://huggingface.co/datasets/AliyunECSAlgos/LMID)

## Contents

1. [Features](#features)
2. [Model and evaluation](#model-and-evaluation)
3. [Technology stack](#technology-stack)
4. [Project structure](#project-structure)
5. [Installation](#installation)
6. [Use the fleet simulator](#use-the-fleet-simulator)
7. [Train the model again ](#train-the-model-again)
8. [Train and evaluate](#train-and-evaluate)
9. [Run the web console](#run-the-web-console)
10. [Monitor real servers](#monitor-real-servers)
12. [Quick command reference](#quick-command-reference)

## Features

- **72-hour failure-risk assessment:** uses approximately 24 hours of historical telemetry to estimate whether a server may fail within the following 72 hours.
- **LightGBM prediction model:** trained on labelled Alibaba LMID server telemetry and exception sequences.
- **37-channel telemetry schema:** covers CPU, scheduling, memory, disk, network, power and temperature measurements.
- **OS-aware real-server agent:** automatically selects a Windows, Linux or macOS collector and reports unavailable sensors.
- **Multi-server console:** registers servers, receives telemetry over HTTP or WebSockets and displays fleet risk rankings.
- **Signal-group explanations:** shows which groups of features contributed most to a risk score. These are contributing signals, not confirmed root causes.
- **Fleet simulator:** creates multiple simulated servers and injects configurable fault scenarios for demonstrations and interface testing.
- **Diagnostics:** reports sensor availability, source units, normalized values, conversion details and compatibility warnings.

## Model and evaluation

### How the model works

The model is trained on Alibaba LMID data. Each training sample contains approximately one day of 37 telemetry time series, together with an exception-log sequence. Its label indicates whether the server goes down within approximately 72 hours.

The feature pipeline extracts summary statistics from each telemetry series, including mean, standard deviation, minimum, maximum, last value and trend. It also extracts exception-sequence statistics and frequencies for the 30 most common exception codes. The current feature set contains 256 features and is used by a LightGBM classifier.

### Held-out evaluation on Alibaba LMID

The following figures are from `outputs/lmid_holdout_by_server.json`. The evaluation holds out 20% of servers: the model is trained using 80% of servers and evaluated once on the remaining servers. No server appears on both sides of this split.

| Metric | Cross-validation | Server holdout |
|---|---:|---:|
| ROC-AUC | 0.837 | **0.881** (90% interval: 0.836–0.913) |
| PR-AUC vs. chance baseline | — | **22.5×** |
| WARNING: servers flagged | 5.0% | **6.0%** |
| WARNING: precision | 12.7% | **10.4%** |
| WARNING: failures caught (recall) | 53% | **60%** |
| HIGH alert: servers flagged | 1.2% | **1.7%** |
| HIGH alert: precision | 26.6% | **25.8%** |
| HIGH alert: failures caught (recall) | 32% | **42%** |
| Server-level ROC-AUC (one score per server) | 0.74 | **0.67** |

The holdout contains 196 failing servers. The sample failure rate is approximately 1%, so precision will change when the model is used in fleets with a different failure rate. The server-level ROC-AUC is lower than the sample-level result and is included to show performance when scores are aggregated to one result per server.

**Evaluation method:** server-grouped five-fold cross-validation and a separate 20% server-level holdout. Holding out whole Parquet shards is not a valid substitute because the same servers recur across shards. The project audit found 14,878 servers represented in both shards 1–24 and 25–30.

### Interpreting the score

- `risk_score` is a **model score and ranking**, not a calibrated probability, countdown or guarantee of failure.
- The prediction horizon is approximately 72 hours.
- `risk_percentile` indicates the share of healthy validation samples with a lower score; it is not a probability.
- `HEALTHY`, `WARNING` and `HIGH`/`ALERT` levels are derived from thresholds selected using validation data. A `SHUTDOWN`/`CRITICAL` level is only available if validation supports a threshold with at least 50% precision. The reported holdout did not establish such a threshold, so the current model may show only Steady/Watch/Alert levels.
- Signal explanations such as `CPU_LOAD_ANOMALY`, `MEMORY_ANOMALY`, `DISK_ANOMALY`, `POWER_ANOMALY`, `TEMPERATURE_ANOMALY`, `NETWORK_ANOMALY` and `EXCEPTION_LOG_PATTERN` describe contributing feature groups. They are not confirmed root causes; LMID does not provide component-level failure-cause labels.

The benchmark results demonstrate performance on Alibaba LMID. They should not be presented as measured accuracy on independently monitored real-world servers. Real-server deployment still requires matching sensor definitions, units, sampling and exception features, followed by evaluation against actual failure outcomes.

### Additional validation controls

The project includes control experiments in `lmid_audit.py`:

- Without hardware-setting features: ROC-AUC 0.83.
- Failing servers' own healthy samples versus positive samples: ROC-AUC 0.80.
- Three different server splits: ROC-AUC 0.83 / 0.83 / 0.84.
- Exception-log-only model: ROC-AUC 0.80.
- Sensor-only model: ROC-AUC 0.79 (server-level ROC-AUC 0.64).

The LMID timestamps are anonymised per server, so a chronological split is not available. Labels may contain noise, and exception events may partly reflect the failure process.

## Technology stack

| Area | Technologies |
|---|---|
| Language and runtime | Python, JavaScript, HTML5, CSS3 |
| Machine learning | LightGBM, scikit-learn |
| Data processing | NumPy, Pandas, PyArrow |
| Backend and API | FastAPI, Uvicorn, HTTP, WebSockets |
| Server telemetry | psutil, Windows Performance Counters (PDH), WMI/PowerShell, Linux `/proc` and `/sys`, macOS `powermetrics` |
| Hardware monitoring | RAPL, IPMI, Redfish, LibreHardwareMonitor |
| Model and data utilities | Joblib, Hugging Face Hub |
| Testing | Pytest, HTTPX |
| Version control | Git, GitHub |

## Project structure

```text
root/
├── src/                       # LMID preprocessing, training, validation and CLI
├── outputs/                   # trained model and evaluation reports
│   ├── lmid_bundle.joblib
│   ├── lmid_metrics.json
│   └── lmid_holdout_by_server.json
├── lmid_feats/                # cached training features (created during training)
├── gui/
│   ├── run.py                 # web console, default port 8800
│   ├── simulator.py           # fleet simulator, default port 8801
│   ├── engine/scoring.py      # model loading and inference
│   ├── collector/             # OS collectors, normalization and diagnostics
│   ├── agent.py               # real-server agent entry point
│   ├── sim/                   # synthetic telemetry and fault recipes
│   ├── web/                   # console frontend
│   ├── sim_web/               # simulator frontend
│   └── tests/                 # GUI and collector tests
├── tests/                     # data and model tests
├── requirements.txt
└── README.md
```

## Installation

The commands below use Windows PowerShell from the project root (the folder containing `src` and `gui`). Python 3.9 or newer is required; Python 3.13 is used in the setup instructions.

```powershell
git clone https://github.com/Ucoder69/Nocktal-System-Failures-Predictor.git
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cd gui
python run.py #starts the app
```
Open [http://127.0.0.1:8800](http://127.0.0.1:8800). The console loads `lmid_bundle.joblib` and `lmid_metrics.json` from `root/outputs/`. Set `LMID_MODEL_DIR` to use another model directory. If `lmid_holdout_by_server.json` is present, the server drawer can show the server-holdout evaluation; otherwise it uses cross-validation results.

After retraining, restart `run.py` to load the new model. The UI displays the status levels supported by the model's validation thresholds.

## Use the fleet simulator

Start the simulator in a second terminal:

```powershell
cd gui
python simulator.py
```

Open [http://127.0.0.1:8801](http://127.0.0.1:8801).

The simulator supports:

- Creating one simulated server or a fleet of up to 50 servers (`sim-lmid-01`, `sim-lmid-02`, and so on).
- Registering simulated servers with the console automatically or using tokens manually.
- Connecting, running, pausing, stepping, resetting and disconnecting individual servers or the full fleet.
- Selecting a server to inspect its connection, failure scenario and telemetry stream independently.
- Applying fault scenarios such as exception storms, memory pressure, thermal stress, power, disk, network, combined faults and shutdown precursors.
- Scheduling fault windows by simulated day and hour. Windows can ramp up, overlap and end with a simulated power-off.

Server names, tokens, addresses and simulation speeds are stored in `.sim_fleet.json` by default. Set `LMID_SIM_STATE` to use another location. Fault scenarios are not saved.

Simulator API endpoints include `POST /api/servers`, `POST /api/servers/{id}/...`, `POST /api/fleet/...` and `GET /api/servers/{id}/telemetry`.

**Simulation note:** the simulator generates synthetic what-if telemetry. It is useful for demonstrations and interface testing, but its scenarios are not measured failure histories and do not establish real-world prediction accuracy.
## Train the model again 

### Download the dataset

Nocktal uses Alibaba LMID, available as `AliyunECSAlgos/LMID` on Hugging Face. The dataset is licensed under CC-BY-NC-SA-4.0 (non-commercial). Each Parquet shard is approximately 0.75–1.0 GB; downloading 30 shards requires roughly 25–30 GB of storage.

```powershell
python -m pip install -U huggingface_hub
1..30 | ForEach-Object { hf download AliyunECSAlgos/LMID "open_train/$_.parquet" --repo-type dataset --local-dir .\LMID }
```

More shards provide more examples of failures. The project notes approximately 82 failing servers from 3 shards, 185 from 6 shards and 980 from 30 shards. Check an individual shard with:

```powershell
python lmid_check.py LMID\open_train\1.parquet
```

### Train and evaluate

#### 1. Run the server-disjoint holdout evaluation

```powershell
python -m src.lmid_cli holdout --data LMID/open_train --shards 1-30 --by-server 0.2
```

This trains on 80% of the servers, selects thresholds using training-side cross-validation, and evaluates the remaining 20% once. It writes `outputs\lmid_holdout_by_server.json`.

#### 2. Train the final model

After measuring the holdout performance, train the model that the console will use:

```powershell
python -m src.lmid_cli train --data LMID/open_train --shards 1-30
```

The first run parses the Parquet shards and caches features in `lmid_feats\`; it can take tens of minutes. Later runs reuse the cache. Training writes:

| File | Description |
|---|---|
| `outputs\lmid_bundle.joblib` | Model, thresholds and feature list |
| `outputs\lmid_metrics.json` | Cross-validation metrics, interval analysis and thresholds |
| `outputs\lmid_feature_importance.csv` | Feature importance information |

You can select other shard ranges, for example `--shards 1-6` or `--shards 1-24`. For a final run, use all shards available to you. Restart the console after retraining so it loads the updated model.

#### 3. Score a Parquet shard (optional)

```powershell
python -m src.lmid_cli score --input LMID/open_train/6.parquet --max-servers 500
```

This writes `outputs\server_risk_report.json`.

#### 4. Synthetic smoke test

Synthetic data is useful for testing the pipeline, not for measuring model accuracy:

```powershell
python tests/make_synthetic_lmid.py real tmp/syn
python -m src.lmid_cli train --data tmp/syn --cache tmp/feats
```


## Monitor real servers

### Start a local agent

1. Start the console and choose **Add server**.
2. Give the server a name and copy its token.
3. Open a second PowerShell window, activate the project virtual environment, and run:

```powershell
python -m pip install psutil
cd gui
python agent.py --token PASTE_TOKEN_HERE
```

The agent detects Windows, Linux or macOS automatically. The default collection interval is 60 seconds, and it maintains up to 1,440 readings per channel (24 hours at the default interval). The console can accept an initial sample after at least five readings for each of at least ten channels; for the intended daily assessment, allow the agent to build a full 24-hour history. For a quick interface demonstration, `--interval 2` produces a score sooner, but with a much shorter history than the model's training input.

### Run on a remote server

On the console machine, allow remote connections and start the console:

```powershell
$env:LMID_BIND_HOST = "0.0.0.0"
cd gui
python run.py
```

If required, create a firewall rule from an elevated PowerShell window:

```powershell
New-NetFirewallRule -DisplayName "Nocktal console" -Direction Inbound -Protocol TCP -LocalPort 8800 -Action Allow
```

Find the console machine's IP address using `ipconfig`. Register the remote server in the UI and copy its token. Copy both `gui\agent.py` and the complete `gui\collector\` folder to the remote machine, install `psutil`, and run:

```powershell
python -m pip install psutil
python agent.py --token PASTE_TOKEN_HERE --url http://CONSOLE_IP:8800
```

On Linux, use `python3 -m pip install psutil` and `python3 agent.py --token TOKEN --url http://CONSOLE_IP:8800`. A systemd service can be used to keep the agent running.

### Real-server collection status

The agent collects numerical telemetry from the channels available on the host. Typical coverage without additional hardware access is approximately 28–29 channels on Linux, 13 on stock Windows and 16 on macOS. Temperature and power collection may require optional hardware interfaces or elevated privileges. Missing sensors are reported as unavailable or unsupported; they are not replaced with zeros or estimates.

The current real-server agent collects numerical telemetry but does not yet collect and map native Windows/Linux operating-system events into the LMID exception-token vocabulary. The ingestion API accepts LMID-compatible `input_ids` and `input_time_diff` fields when supplied. Native OS event IDs must not be inserted directly unless they have been mapped to the LMID vocabulary. An empty exception sequence from the real-server agent should not be interpreted as proof that the host generated no exceptions.

## Quick command reference

| Goal | Command |
|---|---|
| Create environment | `py -3.13 -m venv .venv` |
| Install dependencies | `python -m pip install -r requirements.txt` and `python -m pip install -r gui\requirements.txt` |
| Download one shard | `hf download AliyunECSAlgos/LMID "open_train/1.parquet" --repo-type dataset --local-dir .\LMID` |
| Train final model | `python -m src.lmid_cli train --data LMID/open_train --shards 1-30` |
| Measure server holdout | `python -m src.lmid_cli holdout --data LMID/open_train --shards 1-30 --by-server 0.2` |
| Score a shard | `python -m src.lmid_cli score --input LMID/open_train/6.parquet` |
| Start console | `cd gui; python run.py` |
| Start simulator | `cd gui; python simulator.py` |
| Start local agent | `cd gui; python agent.py --token TOKEN` |
| Agent diagnostics | `cd gui; python agent.py --diagnostics --json report.json` |
| Start remote agent | `python agent.py --token TOKEN --url http://CONSOLE_IP:8800` |

