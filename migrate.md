# Handoff: server failure prediction (Tier 2), LMID only

**STATUS 2026-12-18:** LMID pipeline built, run on the user's real data (30 shards), validated with a server hold-out. The earlier ClusterWise (GPU XID) and M100 work, the `nocktal` live monitor and the GPU-XID model were tested, found to have no usable signal, and removed from the project.

## Layout
- `src/lmid.py` features, `train`, thresholds, `RiskPredictor`, `score_parquet`; `src/lmid_cli.py` `train | holdout | score`; `src/lmid_holdout.py` hold-outs.
- `lmid_check.py`, `lmid_model_check.py`, `lmid_audit.py` data checks; `tests/make_synthetic_lmid.py` synthetic data for smoke tests.
- `outputs/` `lmid_bundle.joblib`, `lmid_metrics.json`, `lmid_holdout_by_server.json`, `server_risk_report.json`.
- `gui/` Nocktal fleet console + telemetry simulator (see `gui/README.md`; `cd gui && python -m pytest -q` -> 21 passed). It reads the model from `outputs/`; no model prediction is shown in the simulator.

## Key facts
- One sample = one day of 37 sensor series (comma-separated text) + exception-log sequence. Label = server goes down within ~72 h (lead time min 1.8 min, median ~43 h, max 72 h). Timestamps are anonymised, so split by server, **never by shard** (server IDs recur across shards: 14,878 servers were in both shards 1-24 and 25-30).
- Model: LightGBM on 256 features. Alert levels from out-of-fold scores: watch = stricter of 70 % recall or ~5 % flagged; alert = best F1; shutdown = first threshold with >=50 % precision and >=20 positives, else none.
- Results: 24-shard CV ROC 0.868; server hold-out (196 failing servers) ROC 0.881 (0.836-0.913), PR-AUC 22.5x, server-level 0.670; watch 6.0 % flagged / 10.4 % precision / 59.9 % recall; alert 1.7 % / 25.8 % / 42.0 %; no shutdown level.
- Audit (6 shards): exception log is the main driver (0.80 alone), sensors alone 0.79; no hardware-setting confound; flat across hours before failure.
- Caveats: anonymised times, possible label noise, exception log may partly reflect the failure, non-commercial licence, sample base rate (~1 %) is not a deployment base rate.

## Still to run by the owner
`python -m src.lmid_cli train --data LMID/open_train --shards 1-30`, then `score`, then `cd gui; python run.py` and `python simulator.py`.

## GUI changes (2026-12-18)
Fixed a crash when the model has no SHUTDOWN threshold; thresholds now come from the model; agents get only a delivery receipt; samples with fewer than 10 usable sensor channels get HTTP 422; removed unused files and dependencies.
