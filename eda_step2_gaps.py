from pathlib import Path
import numpy as np
import pandas as pd

CSV_PATH = Path("outputs/full_480/node_snapshots_480cycles.csv")
OUT_DIR = Path("outputs/full_480")
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)
df["dt"] = pd.to_datetime(df["timestamp"], errors="coerce")
df = df.sort_values(["dt", "node_id"]).reset_index(drop=True)

# 1. Cycle-level timing & completeness
cycles = (
    df.groupby("cycle", as_index=False)
    .agg(
        dt=("dt", "first"),
        snapshot_complete=("snapshot_complete", "first"),
        ok_nodes=("status", lambda s: (s == "ok").sum()),
        missing_nodes=("status", lambda s: (s == "missing").sum()),
        closures=("road_closure", lambda s: (s == True).sum()),
    )
    .sort_values("dt")
    .reset_index(drop=True)
)
cycles["gap_min"] = cycles["dt"].diff().dt.total_seconds() / 60.0

print("=== CYCLES WITH MISSING NODES OR ROAD CLOSURES ===")
weird_cycles = cycles[(cycles["missing_nodes"] > 0) | (cycles["closures"] > 0) | (cycles["gap_min"] > 20) | (cycles["gap_min"] < 10)]
print(f"Count of irregular/notable cycles: {len(weird_cycles)}")
print(weird_cycles[["cycle", "dt", "gap_min", "ok_nodes", "missing_nodes", "closures"]].head(20).to_string(index=False))

# 2. Corridor-level missingness, closures, and speed stats
by_corridor = (
    df.groupby(["node_id", "corridor_name"], as_index=False)
    .agg(
        total_rows=("status", "count"),
        ok_rows=("status", lambda s: (s == "ok").sum()),
        missing_rows=("status", lambda s: (s == "missing").sum()),
        closure_true=("road_closure", lambda s: (s == True).sum()),
        mean_speed=("current_speed_kmph", "mean"),
        min_speed=("current_speed_kmph", "min"),
        max_speed=("current_speed_kmph", "max"),
        mean_congestion=("congestion_index", "mean"),
    )
    .sort_values("node_id")
)
print("\n=== PER-CORRIDOR SUMMARY ===")
print(by_corridor.to_string(index=False))

# 3. Hourly speed & congestion profile (helps check diurnal pattern vs. overfitting risk)
df["hour"] = df["dt"].dt.hour
by_hour = (
    df[df["status"] == "ok"]
    .groupby("hour", as_index=False)
    .agg(
        n_obs=("current_speed_kmph", "count"),
        mean_speed=("current_speed_kmph", "mean"),
        mean_congestion=("congestion_index", "mean"),
    )
)
print("\n=== HOURLY TRAFFIC PROFILE (OK ROWS) ===")
print(by_hour.to_string(index=False))