import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

SRC_JSONL = Path(
    r"C:\Users\DELL\OneDrive\Desktop\Central Kolkata Traffic & Congestion Prediction\kolkata_traffic_log_23cycles_prev.jsonl"
)
CSV_PATH = Path("outputs/smoke_23/node_snapshots_23cycles.csv")
OUT_DIR = Path("outputs/smoke_23")
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)
df["dt"] = pd.to_datetime(df["timestamp"])
df = df.sort_values(["dt", "node_id"]).reset_index(drop=True)

# 1. Check time gaps between consecutive cycles
cycle_times = df.groupby("cycle", as_index=False)["dt"].first().sort_values("dt")
gaps_min = cycle_times["dt"].diff().dt.total_seconds().dropna() / 60.0
print("=== CYCLE TIME INTERVALS (MINUTES) ===")
if not gaps_min.empty:
    print(f"min={gaps_min.min():.2f}, median={gaps_min.median():.2f}, max={gaps_min.max():.2f}")

# 2. Pivot speed matrix: shape (T, N)
speed_mat = df.pivot(index="dt", columns="node_id", values="current_speed_kmph").sort_index()
T, N = speed_mat.shape
corridors = (
    df.drop_duplicates("node_id")
    .sort_values("node_id")[["node_id", "corridor_name"]]
    .set_index("node_id")["corridor_name"]
    .to_dict()
)
print(f"\nSpeed matrix shape: (T={T}, N={N}) | Corridors: {corridors}")

# 3. Build 8x8 graph adjacency matrix from query_lat/query_lon (Gaussian kernel)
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
                coords[nid] = (float(lat), float(lon))

adj = np.eye(N, dtype=np.float32)
if len(coords) == N:
    # Approximate km distance via equirectangular projection around Kolkata (~22.56 deg N)
    lat_rad = np.radians(22.56)
    pts = np.zeros((N, 2), dtype=np.float64)
    for i in range(N):
        lat, lon = coords[i]
        x = np.radians(lon) * np.cos(lat_rad) * 6371.0
        y = np.radians(lat) * 6371.0
        pts[i] = (x, y)
    dist = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    sigma = max(np.median(dist[dist > 0]), 1.0)
    adj = np.exp(-(dist ** 2) / (sigma ** 2)).astype(np.float32)
    np.fill_diagonal(adj, 1.0)
    print("Built 8x8 spatial adjacency matrix from node lat/lon coordinates.")
else:
    print("Coords missing for some nodes; using identity adjacency fallback.")

np.save(OUT_DIR / "adj_8x8.npy", adj)

# 4. Build sliding windows: past L steps -> next H=1 step (no future leakage)
L = 3
X_list, Y_list = [], []
vals = speed_mat.to_numpy(dtype=np.float32)  # (T, N)
for t in range(L, T):
    X_list.append(vals[t - L : t])  # (L, N)
    Y_list.append(vals[t])          # (N,)

X = np.stack(X_list, axis=0)  # (S, L, N) where S = T - L
Y = np.stack(Y_list, axis=0)  # (S, N)
S = X.shape[0]

# Strict chronological split for 20 samples: 14 train, 3 val, 3 test
n_train = max(int(0.7 * S), 1)
n_val = max(int(0.15 * S), 1)
n_test = S - n_train - n_val
if n_test < 1:
    n_test = 1
    n_train = max(S - n_val - n_test, 1)

idx_tr = slice(0, n_train)
idx_va = slice(n_train, n_train + n_val)
idx_te = slice(n_train + n_val, S)

print(f"Total windows: {S} -> train={n_train}, val={n_val}, test={S - n_train - n_val}")

# Fit scaler ONLY on training targets/inputs
scaler = StandardScaler()
X_tr_flat = X[idx_tr].reshape(n_train, -1)
X_va_flat = X[idx_va].reshape(n_val, -1)
X_te_flat = X[idx_te].reshape(S - n_train - n_val, -1)

scaler.fit(X_tr_flat)
X_tr_s = scaler.transform(X_tr_flat)
X_va_s = scaler.transform(X_va_flat)
X_te_s = scaler.transform(X_te_flat)

def mape(y_true, y_pred):
    mask = np.abs(y_true) > 1e-6
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)

def report_metrics(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    m = mape(y_true, y_pred)
    print(f"{name:22s} | MAE: {mae:6.3f} | RMSE: {rmse:6.3f} | MAPE: {m:6.2f}%")

y_te = Y[idx_te]

# Baseline 1: Persistence (last observed step in window: X[:, -1, :])
pred_persist = X[idx_te][:, -1, :]

# Baseline 2: Ridge Regression
ridge = Ridge(alpha=1.0)
ridge.fit(X_tr_s, Y[idx_tr])
pred_ridge = ridge.predict(X_te_s)

# Baseline 3: Random Forest
rf = RandomForestRegressor(n_estimators=50, random_state=42)
rf.fit(X_tr_s, Y[idx_tr])
pred_rf = rf.predict(X_te_s)

print("\n=== TEST SET METRICS (23-CYCLE SMOKE TEST — SANITY CHECK ONLY) ===")
report_metrics("Persistence", y_te, pred_persist)
report_metrics("Ridge Regression", y_te, pred_ridge)
report_metrics("Random Forest", y_te, pred_rf)