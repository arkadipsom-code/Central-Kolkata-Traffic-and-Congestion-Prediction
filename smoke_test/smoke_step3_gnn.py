from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

CSV_PATH = Path("outputs/smoke_23/node_snapshots_23cycles.csv")
ADJ_PATH = Path("outputs/smoke_23/adj_8x8.npy")

torch.manual_seed(42)
np.random.seed(42)

df = pd.read_csv(CSV_PATH)
df["dt"] = pd.to_datetime(df["timestamp"])
df = df.sort_values(["dt", "node_id"]).reset_index(drop=True)

speed_mat = df.pivot(index="dt", columns="node_id", values="current_speed_kmph").sort_index()
vals = speed_mat.to_numpy(dtype=np.float32)  # (T, N)
T, N = vals.shape

adj = np.load(ADJ_PATH).astype(np.float32)  # (N, N)
# Symmetric normalized adjacency: D^{-1/2} A D^{-1/2}
deg = np.sum(adj, axis=1)
deg_inv_sqrt = np.power(np.clip(deg, 1e-6, None), -0.5)
adj_norm = (deg_inv_sqrt[:, None] * adj) * deg_inv_sqrt[None, :]
A_t = torch.tensor(adj_norm, dtype=torch.float32)

L = 3
X_list, Y_list = [], []
for t in range(L, T):
    X_list.append(vals[t - L : t])  # (L, N)
    Y_list.append(vals[t])          # (N,)

X = np.stack(X_list, axis=0)  # (S, L, N)
Y = np.stack(Y_list, axis=0)  # (S, N)
S = X.shape[0]

n_train = max(int(0.7 * S), 1)
n_val = max(int(0.15 * S), 1)
n_test = S - n_train - n_val
if n_test < 1:
    n_test = 1
    n_train = max(S - n_val - n_test, 1)

# Fit scaler strictly on training data (per-node speed scaling)
scaler = StandardScaler()
scaler.fit(X[:n_train].reshape(-1, N))

def scale_speed(arr):
    shape = arr.shape
    return scaler.transform(arr.reshape(-1, N)).reshape(shape).astype(np.float32)

def inv_scale_speed(arr):
    shape = arr.shape
    return scaler.inverse_transform(arr.reshape(-1, N)).reshape(shape)

X_tr = torch.tensor(scale_speed(X[:n_train])[..., None], dtype=torch.float32)       # (B, L, N, 1)
Y_tr = torch.tensor(scale_speed(Y[:n_train]), dtype=torch.float32)                # (B, N)
X_va = torch.tensor(scale_speed(X[n_train:n_train+n_val])[..., None], dtype=torch.float32)
Y_va = torch.tensor(scale_speed(Y[n_train:n_train+n_val]), dtype=torch.float32)
X_te = torch.tensor(scale_speed(X[n_train+n_val:])[..., None], dtype=torch.float32)
Y_te_raw = Y[n_train+n_val:]

class MiniSTGraphNet(nn.Module):
    """Lightweight Graph Conv + 1D Temporal Conv smoke model (STGCN-style)."""
    def __init__(self, num_nodes: int, in_feat: int = 1, hidden: int = 16, lookback: int = 3):
        super().__init__()
        self.g_proj = nn.Linear(in_feat, hidden)
        self.t_conv = nn.Conv1d(in_channels=hidden, out_channels=hidden, kernel_size=lookback)
        self.act = nn.ReLU()
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, a_norm):
        # x: (B, L, N, F)
        B, L_steps, N_nodes, _ = x.shape
        # Graph propagation across nodes: (B, L, N, F) -> (B, L, N, H)
        h = self.act(self.g_proj(x))
        h = torch.einsum("ij,bljf->blif", a_norm, h)
        # Temporal conv over lookback L for each node independently: (B*N, H, L)
        h_t = h.permute(0, 2, 3, 1).contiguous().view(B * N_nodes, -1, L_steps)
        h_out = self.act(self.t_conv(h_t)).squeeze(-1)  # (B*N, H)
        pred = self.head(h_out).view(B, N_nodes)
        return pred

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = MiniSTGraphNet(num_nodes=N, in_feat=1, hidden=16, lookback=L).to(device)
A_t = A_t.to(device)
X_tr, Y_tr = X_tr.to(device), Y_tr.to(device)
X_va, Y_va = X_va.to(device), Y_va.to(device)
X_te = X_te.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
loss_fn = nn.L1Loss()

for epoch in range(1, 11):
    model.train()
    optimizer.zero_grad()
    out_tr = model(X_tr, A_t)
    loss = loss_fn(out_tr, Y_tr)
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        val_loss = loss_fn(model(X_va, A_t), Y_va).item()
    if epoch in (1, 5, 10):
        print(f"Epoch {epoch:2d} | train_L1={loss.item():.4f} | val_L1={val_loss:.4f}")

model.eval()
with torch.no_grad():
    pred_te_scaled = model(X_te, A_t).cpu().numpy()

pred_te = inv_scale_speed(pred_te_scaled)
mae = mean_absolute_error(Y_te_raw, pred_te)
rmse = np.sqrt(mean_squared_error(Y_te_raw, pred_te))
mask = np.abs(Y_te_raw) > 1e-6
mape = float(np.mean(np.abs((Y_te_raw[mask] - pred_te[mask]) / Y_te_raw[mask])) * 100.0)

print(f"\nMiniSTGraphNet Test | MAE: {mae:6.3f} | RMSE: {rmse:6.3f} | MAPE: {mape:6.2f}%")