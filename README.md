# System failure prediction for servers (Tier 2)

Predicts whether a server goes down within about 72 hours, from its last day of telemetry, with the leading signal groups and a HEALTHY / WARNING / SHUTDOWN status. Trained and validated on real Alibaba LMID data. A web console (`gui/`) shows the results and includes a telemetry simulator.

## What we can truthfully claim
* **Validated on real data** (Alibaba LMID, 30 shards, 559k samples, 33k servers, ~980 failing servers). On a **server hold-out** (20 % of servers never seen in training, 196 failing): ROC-AUC **0.88** (90 % interval 0.84-0.91), PR-AUC 22x chance. A WARNING flag is right ~10 % of the time (catches 60 % of failures, flags 6 % of servers); a HIGH alert ~26 % (catches 42 %, flags 1.7 %).
* The score is a **risk ranking**, not an alarm. The horizon is ~72 h, which satisfies "at least 30 minutes".
* Causes are **signal groups** (exception log, CPU, memory, disk, power, temperature, network), **not root causes**. LMID has no component-level labels.
* ROC-AUC is flat (0.78-0.87) across 0-73 h before failure, so do not claim "stronger as failure nears".

Full step-by-step instructions (download, train, test, web UI, local and remote servers) are in `setup.md`.

## Quick start (PowerShell, from the project root)
```powershell
pip install -r requirements.txt
python -m src.lmid_cli train --data LMID/open_train --shards 1-30      # first run parses shards (slow), then cached in .\lmid_feats
python -m src.lmid_cli holdout --data LMID/open_train --shards 1-30 --by-server 0.2   # honest test -> outputs\lmid_holdout_by_server.json
python -m src.lmid_cli score --input LMID/open_train/6.parquet --max-servers 500       # -> outputs\server_risk_report.json
```
Smoke test without real data (synthetic; metrics are meaningless):
```powershell
python tests/make_synthetic_lmid.py real tmp/syn
python -m src.lmid_cli train --data tmp/syn --cache tmp/feats
```

## Reports for the GUI (JSON, no API)
| File | Written by | Content |
|---|---|---|
| `outputs/server_risk_report.json` | `python -m src.lmid_cli score ...` (run daily / on new data) | per-server 72 h risk, level, causes, current status |
| `outputs/lmid_holdout_by_server.json` | `holdout --by-server` | measured hold-out numbers shown in the console |
| `outputs/lmid_metrics.json` | `train` | all validation numbers (ROC/PR, server-level, interval, by hours-before-failure, thresholds) |

### `server_risk_report.json` structure
```
generated_at, report_type "server_risk_daily"
model{version, horizon_hours 72, horizon_minutes 4320, classes{"0":"SYSTEM_OK","1":"SYSTEM_FAILURE_RISK"}, usable,
      validation{roc_auc, server_level_roc_auc, pr_auc_vs_base, failing_servers, method}, scope, data_source}
total_hosts, counts{HEALTHY, WARNING, SHUTDOWN, UNKNOWN}
hosts[]  (worst first)
  hostname, status, reasons[], prediction (0|1), prediction_label, risk_score, risk_percentile, risk_level
  horizon_hours, top_cause, data_timestamp, recommended_action
  detail{} only for WARNING / SHUTDOWN:
     expected_failure_causes[] {cause, description, confidence, evidence[{feature, value, impact}]}
     current_status{window, cpu_load1_mean, disk_util_mean, total_power_w_mean, cpu1_temp_c_max, mem1_temp_c_max,
                    exception_codes, distinct_exception_codes, alerts[]}
     alert_threshold, watch_threshold, shutdown_threshold (null if none), horizon_hours, model{version, trained_at}
```
* `risk_score` is a model score, **not a probability**. `risk_percentile` = share of healthy validation samples scoring lower.
* Status: `HEALTHY` below the watch threshold (flags at most ~5 % of servers); `WARNING` above it (`risk_level` MEDIUM, or HIGH above the
  best-F1 alert threshold); `SHUTDOWN` (CRITICAL) only above a threshold where validation precision is at least 50 %;
  if the validation never reaches 50 % precision there is no SHUTDOWN level. `UNKNOWN` if the model fails the no-skill guard.
  `SHUTDOWN` is a *recommendation* only.
* Cause names: `EXCEPTION_LOG_PATTERN`, `CPU_LOAD_ANOMALY`, `MEMORY_ANOMALY`, `DISK_ANOMALY`, `POWER_ANOMALY`,
  `TEMPERATURE_ANOMALY`, `NETWORK_ANOMALY` (SHAP contributions of the features in each group).

### Scoring your own servers (input format)
One JSON line per server per day, e.g. from node_exporter / IPMI / your exception log:
```json
{"hostname":"srv01","timestamp":"2026-12-17T00:00:00",
 "sensors":{"cpu_load1":[1.4,1.5,"... ~1440 per-minute values"],"hardware_total_power":[765,713,"..."],"hardware_cpu1_temp":[68,68,"..."]},
 "input_ids":"17-46 17-41 17-21","input_time_diff":"50 55 55"}
```
Sensor names are the 37 LMID columns (`SENSORS` in `src/lmid.py`); a missing sensor is fine (NaN) but accuracy is best when the same
signals as in training are supplied. Then `python -m src.lmid_cli score --input my_samples.jsonl`.
**Integration note:** the score needs per-server CPU / memory / disk / power / temperature series and the exception log. The console (`gui/`) accepts them live; `score` handles daily batches.

## Measured accuracy (real data; `outputs/lmid_holdout_by_server.json`)
`python -m src.lmid_cli holdout --data LMID/open_train --shards 1-30 --by-server 0.2` - trains on 80 % of servers (thresholds from their own
cross-validation), scores the other 20 % once. No server appears on both sides.

| | cross-validation | server hold-out (196 failing servers) |
|---|---|---|
| ROC-AUC | 0.837 | **0.881** (0.836-0.913) |
| PR-AUC vs chance | - | 22.5x |
| WARNING (watch): servers flagged / flag is correct / failures caught | 5 % / 12.7 % / 53 % | **6.0 % / 10.4 % / 60 %** |
| HIGH alert: servers flagged / flag is correct / failures caught | 1.2 % / 26.6 % / 32 % | **1.7 % / 25.8 % / 42 %** |
| SHUTDOWN level | none: precision never reached 50 % | - |
| server-level ROC-AUC (one score per server) | 0.74 | 0.67 (noisier) |

Do **not** evaluate by holding out whole shards: **the same servers recur across shards** (14,878 servers were in both shards 1-24 and 25-30), so a shard hold-out
is not server-disjoint; removing the overlap left a 4 % skewed subset (ROC 0.70, unrepresentative).
Precision depends on the failure rate (here ~1 % of samples), so a fleet with a different rate will see different precision.

## How the LMID model was built and validated
* Data: Alibaba LMID, one sample = one day of 37 telemetry series (text) + exception-log sequence of one server; label = server goes down within
  about 72 h (positives: lead time min 1.8 min, median 43 h, max 72 h).
* Features: mean/std/min/max/last/trend per series, exception-log counts and the 30 most common codes (256 features), LightGBM.
* Validation: **server-grouped** 5-fold (times are anonymised per server, so no chronological split). Never a server on both sides.
* Controls run (`lmid_audit.py`, 185 failing servers): without hardware-setting features ROC 0.83; failing servers' own healthy samples
  vs positives 0.80; three different server splits 0.83 / 0.83 / 0.84; exception-log only 0.80, sensors only 0.79 (server-level 0.64).
* Caveats: anonymised timestamps, label noise possible, exception log may partly reflect the failure process, dataset licence CC-BY-NC-SA-4.0
  (non-commercial), sample base rate is not the deployment base rate (so precision here will not transfer 1:1).

## Fleet console (gui/)

`gui/` is a separate web app that scores incoming telemetry with the model in `outputs/` and shows each server's 72-hour risk, trend, leading signal group and how much to trust each alert level (measured precision and recall). It also contains a telemetry simulator that sends synthetic sensors to the console; the simulator does not display predictions.

```powershell
cd gui
python -m pip install -r requirements.txt
python run.py          # console   http://127.0.0.1:8800
python simulator.py    # simulator http://127.0.0.1:8801
```

It reads `outputs\lmid_bundle.joblib` and `outputs\lmid_metrics.json` (override with `LMID_MODEL_DIR`), plus `lmid_holdout_by_server.json` if present. Retrain with `train --shards 1-30` and restart the console to use the new model. If a model has no shutdown-level threshold the console shows no Critical level. See `gui/README.md`; its 21 tests run with `python -m pytest -q` inside `gui/`.

---

# Data
Alibaba LMID, HF `AliyunECSAlgos/LMID` (CC-BY-NC-SA-4.0, non-commercial): 180k servers, ~4 months, 37 telemetry dimensions + exception logs; shards `open_train/N.parquet`, 0.75-1.0 GB each.
Download: `hf download AliyunECSAlgos/LMID "open_train/1.parquet" --repo-type dataset --local-dir .\LMID`.
Checks: `lmid_check.py` (one shard), `lmid_model_check.py` (quick model check), `lmid_audit.py` (leakage / confound controls).
