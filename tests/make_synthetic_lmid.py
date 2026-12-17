"""SYNTHETIC LMID-like shards for a smoke test of the pipeline. NOT real data; never report its metrics.
   python tests/make_synthetic_lmid.py real tmp/syn   (scenario: real | confound)"""
import sys, numpy as np, pandas as pd, uuid
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from src import lmid as L
scen, out = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)
import os; os.makedirs(out, exist_ok=True)
def txt(a): return ",".join(f"{v:.3f}" for v in a)
rows = []
n_srv, n_fail = 1500, 40
for s in range(n_srv):
    sid = str(uuid.UUID(int=int(rng.integers(0, 2**63))))
    fail = s < n_fail
    hp = 100 + rng.normal(0, 5)
    if fail and scen == "confound": hp -= 40          # static config differs
    k = 10 if fail else (1 if rng.random() < .7 else 3)
    for j in range(k):
        lead = rng.uniform(0.5, 72) if fail else None
        t = pd.Timestamp("2100-01-01") + pd.Timedelta(hours=float(rng.uniform(0, 500)))
        r = dict(nc_ip_id=sid, sample_time=str(t), down_start_time=str(t + pd.Timedelta(hours=lead)) if fail else "",
                 label_key="1" if fail else "0")
        for c in L.SENSORS:
            base = 50 + rng.normal(0, 3)
            a = base + rng.normal(0, 1, 60)
            if c == "mem_hugepages_free": a = hp + rng.normal(0, .01, 60)
            if fail and scen == "real" and c == "cpu_user":
                a = a + np.linspace(0, 12 * (1 - lead / 72), 60)   # ramps harder when closer
            r[c] = txt(a)
        r["input_ids"] = " ".join(rng.choice(["17-46", "17-41", "17-30"], int(rng.integers(1, 9))))
        r["input_time_diff"] = " ".join(str(int(x)) for x in rng.integers(10, 5000, 5))
        rows.append(r)
df = pd.DataFrame(rows)
half = len(df) // 2
df.iloc[:half].to_parquet(f"{out}/1.parquet"); df.iloc[half:].to_parquet(f"{out}/2.parquet")
print(scen, len(df), "rows")
