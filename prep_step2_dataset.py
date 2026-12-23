import json
from pathlib import Path
import numpy as np
import pandas as pd

SRC_JSONL = Path(
    r"C:\Users\DELL\OneDrive\Desktop\Central Kolkata Traffic & Congestion Prediction\Kolkata_traffic_log.jsonl"
)
CSV_PATH = Path("outputs/full_480/node_snapshots_480cycles.csv")
OUT_DIR = Path("outputs/full_480")
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)
df["dt"] = pd.to_datetime(df["timestamp"], errors="coerce")
df = df.dropna(subset=["dt", "node_id"]).sort_values(["dt", "node_id"]).reset_index(drop=True)

# Mark speed as NaN whenever status != 'ok' or speed is invalid
is_ok = (df["status"] == "ok") & df["current_speed_kmph"].notna()
df["speed_clean"] = np.where(is_ok, df["current_speed_kmph"].astype(float), np.nan)
df["closure_clean"] = np.where(df["road_closure"] == True, 1.0, 0.0)

corridors = (
    df.drop_duplicates("node_id")
    .sort_values("node_id")[["node_id", "corridor_name"]]
    .set_index("node_id")["corridor_name"]
    .to_dict()
)
N = len(corridors)

# 1. Build thresholded Gaussian adjacency matrix (sigma = std of pairwise distances, kappa = median distance)
coords = {}
with SRC_JSONL.open("r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        rec = json.loads(line)
        for node in rec.get("nodes", []):
            nid = node.get("node_id")
            lat, lon = node.get("query_lat"), node.get("query_lon")
            if nid is not None and lat is not None and lon is not None:
                coords[int(nid)] = (float(lat), float(lon))

adj = np.eye(N, dtype=np.float32)
if len(coords) == N:
    lat_rad = np.radians(22.56)
    pts = np.zeros((N, 2), dtype=np.float64)
    for i in range(N):
        lat, lon = coords[i]
        pts[i, 0] = np.radians(lon) * np.cos(lat_rad) * 6371.0
        pts[i, 1] = np.radians(lat) * 6371.0
    dist = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    pos_dists = dist[dist > 0]
    sigma = float(np.std(pos_dists)) if len(pos_dists) > 0 else 1.0
    kappa = float(np.median(pos_dists)) if len(pos_dists) > 0 else np.inf
    sigma = max(sigma, 1e-3)
    w = np.exp(-(dist ** 2) / (sigma ** 2))
    w = np.where((np.arange(N)[:, None] != np.arange(N)[None, :]) & (dist <= kappa), w, 0.0)
    np.fill_diagonal(w, 1.0)
    adj = w.astype(np.float32)

np.save(OUT_DIR / "adj_8x8.npy", adj)

# 2. Pivot to regular 15-minute grid (nearest observation within 7.5 min tolerance)
raw_pivot = df.pivot_table(index="dt", columns="node_id", values="speed_clean", aggfunc="mean").sort_index()
closure_pivot = df.pivot_table(index="dt", columns="node_id", values="closure_clean", aggfunc="max").sort_index()

start_grid = raw_pivot.index.min().floor("15min")
end_grid = raw_pivot.index.max().ceil("15min")
grid_idx = pd.date_range(start=start_grid, end=end_grid, freq="15min")

# Reindex onto 15-min grid using tolerance of 7 min 30 sec so timestamps map cleanly
grid_obs = pd.DataFrame(index=grid_idx, columns=range(N), dtype=float)
grid_closure = pd.DataFrame(index=grid_idx, columns=range(N), dtype=float)

for col in range(N):
    s_col = raw_pivot[col].dropna() if col in raw_pivot.columns else pd.Series(dtype=float)
    if not s_col.empty:
        aligned = s_col.reindex(grid_idx, method="nearest", tolerance=pd.Timedelta("7min30s"))
        grid_obs[col] = aligned.values

    c_col = closure_pivot[col].dropna() if col in closure_pivot.columns else pd.Series(dtype=float)
    if not c_col.empty:
        c_aligned = c_col.reindex(grid_idx, method="nearest", tolerance=pd.Timedelta("7min30s")).fillna(0.0)
        grid_closure[col] = c_aligned.values

obs_mask = grid_obs.notna().astype(int)

# 3. Bounded linear interpolation (limit=3 steps -> up to 45 min); leave long outages (like 278.7m) as NaN
grid_interp = grid_obs.interpolate(method="linear", limit=3, limit_area="inside")
imputed_mask = ((grid_obs.isna()) & (grid_interp.notna())).astype(int)
still_missing_mask = grid_interp.isna().astype(int)

grid_obs.to_csv(OUT_DIR / "grid_15min_speed_raw.csv")
grid_interp.to_csv(OUT_DIR / "grid_15min_speed_interp.csv")
obs_mask.to_csv(OUT_DIR / "grid_15min_obs_mask.csv")

# 4. Build compact, leakage-free tabular features (lags 1, 2, 4 -> 15m, 30m, 60m + neighbor lag-1 + cyclical time)
rows = []
hour_float = grid_idx.hour + grid_idx.minute / 60.0
sin_tod = np.sin(2 * np.pi * hour_float / 24.0)
cos_tod = np.cos(2 * np.pi * hour_float / 24.0)
is_wknd = (grid_idx.day_of_week >= 5).astype(int)

# Row-normalized neighbor weights excluding self-loop for spatial neighbor average
nbr_w = adj.copy()
np.fill_diagonal(nbr_w, 0.0)
row_sums = nbr_w.sum(axis=1, keepdims=True)
nbr_w = np.where(row_sums > 0, nbr_w / np.clip(row_sums, 1e-6, None), 0.0)

interp_vals = grid_interp.to_numpy(dtype=float)  # (T_g, N)
obs_vals = obs_mask.to_numpy(dtype=int)
imp_vals = imputed_mask.to_numpy(dtype=int)
cls_vals = grid_closure.to_numpy(dtype=float)

# Target: next 15-min step (t + 1) using interpolated speed where available (and raw target tracked)
raw_vals = grid_obs.to_numpy(dtype=float)

for t in range(4, len(grid_idx) - 1):
    # Skip if target at t+1 is still missing after bounded interpolation
    if np.isnan(interp_vals[t + 1]).all():
        continue

    nbr_lag1 = interp_vals[t] @ nbr_w.T  # (N,)
    for n in range(N):
        y_next = interp_vals[t + 1, n]
        y_next_raw = raw_vals[t + 1, n]
        if np.isnan(y_next):
            continue

        lag1 = interp_vals[t, n]
        lag2 = interp_vals[t - 1, n]
        lag4 = interp_vals[t - 3, n]
        if np.isnan(lag1) or np.isnan(lag2) or np.isnan(lag4):
            continue

        rows.append({
            "dt": grid_idx[t],
            "target_dt": grid_idx[t + 1],
            "node_id": n,
            "corridor_name": corridors[n],
            "lag1_speed": lag1,
            "lag2_speed": lag2,
            "lag4_speed": lag4,
            "roll4_mean_speed": float(np.nanmean(interp_vals[t - 3 : t + 1, n])),
            "nbr_lag1_speed": float(nbr_lag1[n]),
            "lag1_is_obs": int(obs_vals[t, n]),
            "lag1_is_imputed": int(imp_vals[t, n]),
            "road_closure": float(cls_vals[t, n]),
            "sin_tod": float(sin_tod[t]),
            "cos_tod": float(cos_tod[t]),
            "is_weekend": int(is_wknd[t]),
            "target_speed_15m": float(y_next),
            "target_is_raw_obs": int(not np.isnan(y_next_raw)),
        })

feat_df = pd.DataFrame(rows)
feat_df.to_csv(OUT_DIR / "features_15min_lag1.csv", index=False)

print("=== STEP 2 PREPROCESSING SUMMARY ===")
print(f"15-min grid steps: {len(grid_idx)} ({grid_idx.min()} -> {grid_idx.max()})")
print(f"Originally observed cells: {int(obs_mask.sum().sum())} / {obs_mask.size}")
print(f"Short-gap linearly imputed cells (<=45m): {int(imputed_mask.sum().sum())}")
print(f"Remaining NaN cells (long gaps like 278.7m): {int(still_missing_mask.sum().sum())}")
print(f"Leakage-free supervised rows built: {len(feat_df)}")