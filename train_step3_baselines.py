from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEAT_PATH = Path("outputs/full_480/features_15min_lag1.csv")
df = pd.read_csv(FEAT_PATH)
df["target_dt"] = pd.to_datetime(df["target_dt"])
df = df.sort_values(["target_dt", "node_id"]).reset_index(drop=True)

feature_cols = [
    "lag1_speed",
    "lag2_speed",
    "lag4_speed",
    "roll4_mean_speed",
    "nbr_lag1_speed",
    "lag1_is_obs",
    "lag1_is_imputed",
    "road_closure",
    "sin_tod",
    "cos_tod",
    "is_weekend",
]
target_col = "target_speed_15m"

# Chronological split by unique target timestamps (70% train / 15% val / 15% test)
unique_times = np.sort(df["target_dt"].unique())
n_t = len(unique_times)
t_train_end = unique_times[int(0.70 * n_t)]
t_val_end = unique_times[int(0.85 * n_t)]

tr_mask = df["target_dt"] < t_train_end
va_mask = (df["target_dt"] >= t_train_end) & (df["target_dt"] < t_val_end)
te_mask = df["target_dt"] >= t_val_end

X_tr, y_tr = df.loc[tr_mask, feature_cols], df.loc[tr_mask, target_col].to_numpy(dtype=float)
X_va, y_va = df.loc[va_mask, feature_cols], df.loc[va_mask, target_col].to_numpy(dtype=float)
X_te, y_te = df.loc[te_mask, feature_cols], df.loc[te_mask, target_col].to_numpy(dtype=float)
te_raw_obs = df.loc[te_mask, "target_is_raw_obs"].to_numpy(dtype=int) == 1

print(f"Split rows -> train={len(X_tr)}, val={len(X_va)}, test={len(X_te)} (raw test targets={te_raw_obs.sum()})")

def calc_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    valid = np.abs(y_true) > 1e-6
    mape = float(np.mean(np.abs((y_true[valid] - y_pred[valid]) / y_true[valid])) * 100.0)
    return mae, rmse, mape

models = {
    "Persistence (lag1)": None,
    "Ridge (alpha=10.0)": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
    "RandomForest (d=6, leaf=10)": RandomForestRegressor(
        n_estimators=150, max_depth=6, min_samples_leaf=10, random_state=42, n_jobs=-1
    ),
    "HistGBR (l2=5.0, leaf=15)": HistGradientBoostingRegressor(
        max_iter=120, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=5.0, random_state=42
    ),
}

print("\n=== BASELINE OVERFITTING & ACCURACY CHECK (15-MIN AHEAD SPEED, km/h) ===")
for name, model in models.items():
    if model is None:
        p_tr = X_tr["lag1_speed"].to_numpy(dtype=float)
        p_va = X_va["lag1_speed"].to_numpy(dtype=float)
        p_te = X_te["lag1_speed"].to_numpy(dtype=float)
    else:
        model.fit(X_tr, y_tr)
        p_tr = model.predict(X_tr)
        p_va = model.predict(X_va)
        p_te = model.predict(X_te)

    tr_mae, _, _ = calc_metrics(y_tr, p_tr)
    va_mae, va_rmse, va_mape = calc_metrics(y_va, p_va)
    te_mae, te_rmse, te_mape = calc_metrics(y_te, p_te)
    raw_mae, raw_rmse, raw_mape = calc_metrics(y_te[te_raw_obs], p_te[te_raw_obs]) if te_raw_obs.any() else (np.nan, np.nan, np.nan)

    print(
        f"{name:28s} | Tr MAE: {tr_mae:5.3f} | Val MAE: {va_mae:5.3f} | "
        f"Test MAE/RMSE/MAPE: {te_mae:5.3f} / {te_rmse:5.3f} / {te_mape:5.2f}% | "
        f"Test(RawObs) MAE: {raw_mae:5.3f}"
    )