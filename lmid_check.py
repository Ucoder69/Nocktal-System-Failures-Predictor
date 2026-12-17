"""Check one LMID shard: are times usable, how long is each sample, how many servers / failures?
    python lmid_check.py LMID/open_train/1.parquet
"""
import sys
import numpy as np
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "LMID/open_train/1.parquet"
df = pd.read_parquet(path)
df["label_key"] = pd.to_numeric(df["label_key"], errors="coerce")   # stored as text in the shard
print("\nrows", len(df), "| servers", df["nc_ip_id"].nunique(), "| positives", int((df.label_key == 1).sum()),
      "| servers with a positive", df.loc[df.label_key == 1, "nc_ip_id"].nunique())

# 1) what is inside a sensor cell? (text, comma separated)
for c in ("cpu_load1", "hardware_total_power", "hardware_cpu1_temp", "mem_free", "input_ids", "input_time_diff"):
    v = df[c].iloc[0]
    if isinstance(v, str):
        parts = v.replace(";", ",").split(",")
        print(f"{c:<22} text, {len(v)} chars, ~{len(parts)} comma-separated items, first: {v[:70]!r}")
    else:
        print(f"{c:<22} type={type(v).__name__} value={str(v)[:70]!r}")

# 2) times
st = pd.to_datetime(df["sample_time"], errors="coerce")
ds = pd.to_datetime(df["down_start_time"].replace({"": np.nan, "None": np.nan}), errors="coerce")
print("\nsample_time parsed:", st.notna().mean().round(3), "| range", st.min(), "->", st.max())
pos = df.label_key == 1
lead = (ds - st)[pos].dt.total_seconds() / 60
print("\nPOSITIVES: lead time = down_start_time - sample_time (minutes)")
print("  with a down_start_time:", int(lead.notna().sum()), "of", int(pos.sum()))
print(lead.describe(percentiles=[.05, .25, .5, .75, .95]).round(1).to_string())
print("  lead >= 30 min:", int((lead >= 30).sum()), "| lead < 0:", int((lead < 0).sum()), "| lead > 4320 (3 days):", int((lead > 4320).sum()))

# 3) samples per server, and spacing inside a server
g = df.assign(t=st).sort_values(["nc_ip_id", "t"]).groupby("nc_ip_id")
print("\nsamples per server:", g.size().describe().round(1).to_dict())
gap = g["t"].diff().dropna().dt.total_seconds() / 3600
print("hours between consecutive samples of one server:", gap.describe(percentiles=[.1, .5, .9]).round(2).to_dict())
print("\ndown_start_time examples for positives:", df.loc[pos, "down_start_time"].head(5).tolist())
print("\nexample positive rows:")
print(df.loc[pos, ["nc_ip_id", "sample_time", "down_start_time", "label_key"]].head(5).to_string(index=False))
