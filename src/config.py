"""Central configuration for the GPU / server failure prediction model."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
DEMO_DATA_PATH = DATA_DIR / "demo" / "telemetry_demo.parquet"
MODEL_PATH = Path(os.getenv("MODEL_PATH", OUT_DIR / "model_bundle.joblib"))

SEED = 42

# ---- Prediction classes (what the REST API returns in `prediction`) ----------
SYSTEM_OK = 0
GPU_FAILURE = 1
LABEL_NAMES = {SYSTEM_OK: "SYSTEM_OK", GPU_FAILURE: "GPU_FAILURE"}

# ---- Horizon: "will a GPU failure happen within the next H minutes?" ---------
MIN_HORIZON_MIN = 30                 # API rejects anything below this
HORIZONS_MIN = [30, 60, 120]         # one model is trained per horizon

# ---- Feature windows (in minutes; converted to rows using the data cadence) --
SHORT_WINDOW_MIN = 10
LONG_WINDOW_MIN = 60

# ---- Failure-event definition ------------------------------------------------
# Consecutive rows with label>0 are one incident; a gap longer than this starts
# a new incident.
EVENT_GAP_MIN = 120

# ---- Training ----------------------------------------------------------------
TRAIN_FRAC, VAL_FRAC = 0.60, 0.20    # remaining 20 % = test (split by TIME)
NEG_STRIDE = 3                       # keep every 3rd healthy row for training
LEAD_LOOKBACK_MIN = 360              # window used to measure alert lead time

# ---- Status thresholds shown in `current_status` (display only, not model) ---
# Illustrative defaults - tune them to your GPU model's datasheet.
CORE_TEMP_WARN_C, CORE_TEMP_CRIT_C = 80.0, 88.0
MEM_TEMP_WARN_C, MEM_TEMP_CRIT_C = 85.0, 95.0
GPU_IMBALANCE_C = 12.0               # GPU hotter than its siblings by this much

# ---- NVIDIA XID codes (for `observed_xid` in the API response) ---------------
XID_DESCRIPTIONS = {
    13: "Graphics engine exception",
    31: "GPU memory page fault",
    43: "GPU stopped processing",
    45: "Preemptive cleanup (after earlier error)",
    48: "Double-bit ECC error",
    61: "Internal micro-controller warning",
    62: "Internal micro-controller halt",
    63: "ECC page retirement / row-remap event",
    64: "ECC page retirement / row-remapper failure",
    74: "NVLink error",
    79: "GPU has fallen off the bus",
    92: "High single-bit ECC error rate",
    94: "Contained ECC error",
    95: "Uncontained ECC error",
}

# ---- Training cadence --------------------------------------------------------
# ClusterWise can be sampled faster than 1/min; everything is mean-resampled to at
# least this step so windows stay small. The API resamples incoming readings too.
MIN_STEP_SECONDS = 60

# ---- Real-time dashboard status ----------------------------------------------
# HEALTHY / WARNING / SHUTDOWN (+ UNKNOWN when there is no / too little data).
FATAL_XIDS = {48, 62, 64, 79, 95}    # XIDs that mean the GPU is already failing
SHUTDOWN_CONSECUTIVE = 2             # consecutive minutes of prediction==1 before SHUTDOWN
STALE_SECONDS = 300                  # no data for this long -> UNKNOWN
BUFFER_MINUTES = 180                 # per-host history kept in memory
MIN_HISTORY_MIN = 10                 # fewer minutes than this -> UNKNOWN
SHUTDOWN_CLEAR_MINUTES = 15          # SHUTDOWN stays latched until this many clean minutes

# ---- What counts as a "failure" ------------------------------------------------
# In ClusterWise every label==1 row carries an XID code. On day 2020-01-01: 85 % were XID 31
# (GPU memory page fault, often caused by the application, not the hardware), the rest 63 / 74.
# None = every label==1 row is a failure. Or restrict, e.g. {48, 63, 64, 74, 79, 92, 94, 95}.
# Easiest way to set it (PowerShell):   $env:FAILURE_XIDS = "63,74,61"      (unset = every label==1 row)
FAILURE_XIDS = {int(x) for x in os.getenv("FAILURE_XIDS", "").replace(" ", "").split(",") if x} or None
REPLAY_MODE = False                  # replay sets True: recorded timestamps are old, so never "stale"
