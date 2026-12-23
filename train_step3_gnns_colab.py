from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path("outputs/full_480")
SPEED_PATH = DATA_DIR / "grid_15min_speed_interp.csv"
MASK_PATH = DATA_DIR / "grid_15min_obs_mask.csv"
ADJ_PATH = DATA_DIR / "adj_8x8.npy"

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Running on device:", device)

# 1. Load 15-min grid matrices and 8x8 adjacency
speed_df = pd.read_csv(SPEED_PATH, index_col=0)
mask_df = pd.read_csv(MASK_PATH, index_col=0)
speed_df.index = pd.to_datetime(speed_df.index)
mask_df.index = pd.to_datetime(mask_df.index)
speed_df = speed_df.sort_index()
mask_df = mask_df.reindex(speed_df.index)

vals = speed_df.to_numpy(dtype=np.float32)          # (T, N)
obs_mask = mask_df.fillna(0).to_numpy(dtype=np.float32)  # (T, N)
T, N = vals.shape

adj = np.load(ADJ_PATH).astype(np.float32)  # (N, N)

def norm_adj_symmetric(a: np.ndarray) -> torch.Tensor:
    a_self = a + np.eye(a.shape[0], dtype=np.float32)
    deg = a_self.sum(axis=1)
    deg_inv_sqrt = np.power(np.clip(deg, 1e-6, None), -0.5)
    return torch.tensor((deg_inv_sqrt[:, None] * a_self) * deg_inv_sqrt[None, :], dtype=torch.float32, device=device)

def norm_adj_random_walk(a: np.ndarray) -> torch.Tensor:
    row_sum = a.sum(axis=1, keepdims=True)
    p = np.where(row_sum > 1e-6, a / np.clip(row_sum, 1e-6, None), 0.0)
    return torch.tensor(p.astype(np.float32), dtype=torch.float32, device=device)

A_sym = norm_adj_symmetric(adj)
P_fwd = norm_adj_random_walk(adj)
P_bwd = norm_adj_random_walk(adj.T)

# 2. Build sliding windows: L=4 steps (60 min) -> t+1 (15 min ahead)
L = 4
X_list, Y_list, M_list = [], [], []
for t in range(L, T - 1):
    x_win = vals[t - L + 1 : t + 1]  # (L, N)
    y_nxt = vals[t + 1]              # (N,)
    m_nxt = obs_mask[t + 1]          # (N,)
    # Require all inputs in window to be finite (interpolated or observed) and target to be finite
    if np.isfinite(x_win).all() and np.isfinite(y_nxt).all():
        X_list.append(x_win)
        Y_list.append(y_nxt)
        M_list.append(m_nxt)

X_all = np.stack(X_list, axis=0)  # (S, L, N)
Y_all = np.stack(Y_list, axis=0)  # (S, N)
M_all = np.stack(M_list, axis=0)  # (S, N)
S = X_all.shape[0]

n_tr = int(0.70 * S)
n_va = int(0.15 * S)
n_te = S - n_tr - n_va

# Fit scaler strictly on training set per corridor
scaler = StandardScaler()
scaler.fit(X_all[:n_tr].reshape(-1, N))

def scale_arr(arr: np.ndarray) -> np.ndarray:
    shp = arr.shape
    return scaler.transform(arr.reshape(-1, N)).reshape(shp).astype(np.float32)

def inv_scale_arr(arr: np.ndarray) -> np.ndarray:
    shp = arr.shape
    return scaler.inverse_transform(arr.reshape(-1, N)).reshape(shp)

X_tr = torch.tensor(scale_arr(X_all[:n_tr])[..., None], device=device)      # (B, L, N, 1)
Y_tr = torch.tensor(scale_arr(Y_all[:n_tr]), device=device)               # (B, N)
M_tr = torch.tensor(M_all[:n_tr], device=device)

X_va = torch.tensor(scale_arr(X_all[n_tr:n_tr+n_va])[..., None], device=device)
Y_va = torch.tensor(scale_arr(Y_all[n_tr:n_tr+n_va]), device=device)
M_va = torch.tensor(M_all[n_tr:n_tr+n_va], device=device)

X_te = torch.tensor(scale_arr(X_all[n_tr+n_va:])[..., None], device=device)
Y_te_raw = Y_all[n_tr+n_va:]
M_te_raw = M_all[n_tr+n_va:]

print(f"Windows -> total={S} (train={n_tr}, val={n_va}, test={n_te})")

# 3. Compact, regularized models inspired by STGCN, DCRNN, and Graph WaveNet

class CompactSTGCN(nn.Module):
    """Gated temporal conv + symmetric graph conv + temporal conv (compact for small data)."""
    def __init__(self, num_nodes: int, lookback: int, hidden: int = 16, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Linear(1, hidden)
        # Gated conv outputs 2*hidden channels for GLU split
        self.t_conv1 = nn.Conv1d(hidden, 2 * hidden, kernel_size=2)
        self.g_w = nn.Linear(hidden, hidden)
        self.t_conv2 = nn.Conv1d(hidden, hidden, kernel_size=lookback - 1)
        self.drop = nn.Dropout(dropout)
        self.out_fc = nn.Linear(hidden, 1)

    def glu(self, x_conv: torch.Tensor) -> torch.Tensor:
        p, q = x_conv.chunk(2, dim=1)
        return p * torch.sigmoid(q)

    def forward(self, x: torch.Tensor, a_sym: torch.Tensor) -> torch.Tensor:
        # x: (B, L, N, 1)
        b, l, n, _ = x.shape
        h = self.in_proj(x)  # (B, L, N, H)
        h_t1 = h.permute(0, 2, 3, 1).reshape(b * n, -1, l)
        h_t1 = self.glu(self.t_conv1(h_t1))  # (B*N, H, L-1)
        l2 = h_t1.shape[-1]
        h_g = h_t1.reshape(b, n, -1, l2).permute(0, 3, 1, 2)  # (B, L-1, N, H)
        h_g = torch.einsum("ij,bljf->blif", a_sym, self.g_w(h_g))
        h_g = F.relu(self.drop(h_g))
        h_t2 = h_g.permute(0, 2, 3, 1).reshape(b * n, -1, l2)
        h_out = F.relu(self.t_conv2(h_t2)).squeeze(-1).reshape(b, n, -1)
        return self.out_fc(h_out).squeeze(-1)  # (B, N)


class DiffusionGRUCell(nn.Module):
    """Bidirectional random-walk diffusion inside a GRU cell (DCRNN spirit)."""
    def __init__(self, num_nodes: int, feat_dim: int, hidden_dim: int, k_steps: int = 2):
        super().__init__()
        self.k_steps = k_steps
        in_total = feat_dim + hidden_dim
        # Number of diffusion terms: identity + k forward + k backward
        n_terms = 1 + 2 * k_steps
        self.gate_lin = nn.Linear(in_total * n_terms, 2 * hidden_dim)
        self.cand_lin = nn.Linear(in_total * n_terms, hidden_dim)

    def diffuse(self, x: torch.Tensor, p_f: torch.Tensor, p_b: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D)
        terms = [x]
        cur_f, cur_b = x, x
        for _ in range(self.k_steps):
            cur_f = torch.einsum("ij,bjd->bid", p_f, cur_f)
            cur_b = torch.einsum("ij,bjd->bid", p_b, cur_b)
            terms.extend([cur_f, cur_b])
        return torch.cat(terms, dim=-1)  # (B, N, D * n_terms)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor, p_f: torch.Tensor, p_b: torch.Tensor) -> torch.Tensor:
        xh = torch.cat([x_t, h_prev], dim=-1)
        z_r = torch.sigmoid(self.gate_lin(self.diffuse(xh, p_f, p_b)))
        z, r = z_r.chunk(2, dim=-1)
        x_rh = torch.cat([x_t, r * h_prev], dim=-1)
        cand = torch.tanh(self.cand_lin(self.diffuse(x_rh, p_f, p_b)))
        return z * h_prev + (1.0 - z) * cand


class CompactDCRNN(nn.Module):
    def __init__(self, num_nodes: int, hidden_dim: int = 16, k_steps: int = 2, dropout: float = 0.25):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cell = DiffusionGRUCell(num_nodes, feat_dim=1, hidden_dim=hidden_dim, k_steps=k_steps)
        self.drop = nn.Dropout(dropout)
        self.out_fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, p_f: torch.Tensor, p_b: torch.Tensor) -> torch.Tensor:
        # x: (B, L, N, 1)
        b, l, n, _ = x.shape
        h = torch.zeros(b, n, self.hidden_dim, device=x.device, dtype=x.dtype)
        for t in range(l):
            h = self.cell(x[:, t], h, p_f, p_b)
        return self.out_fc(self.drop(h)).squeeze(-1)  # (B, N)


class CompactGraphWaveNet(nn.Module):
    """Dilated causal 1D conv + graph conv + small adaptive node embedding."""
    def __init__(self, num_nodes: int, hidden: int = 16, emb_dim: int = 4, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Linear(1, hidden)
        self.e1 = nn.Parameter(0.05 * torch.randn(num_nodes, emb_dim))
        self.e2 = nn.Parameter(0.05 * torch.randn(num_nodes, emb_dim))
        # Dilation 1 and dilation 2 over time
        self.t_filter1 = nn.Conv1d(hidden, hidden, kernel_size=2, dilation=1, padding=1)
        self.t_gate1 = nn.Conv1d(hidden, hidden, kernel_size=2, dilation=1, padding=1)
        self.g_w1 = nn.Linear(hidden * 2, hidden)

        self.t_filter2 = nn.Conv1d(hidden, hidden, kernel_size=2, dilation=2, padding=2)
        self.t_gate2 = nn.Conv1d(hidden, hidden, kernel_size=2, dilation=2, padding=2)
        self.g_w2 = nn.Linear(hidden * 2, hidden)

        self.drop = nn.Dropout(dropout)
        self.out_fc = nn.Linear(hidden, 1)

    def adaptive_adj(self) -> torch.Tensor:
        return F.softmax(F.relu(self.e1 @ self.e2.T), dim=-1)

    def block(self, h_bnl: torch.Tensor, t_f, t_g, g_w, p_f: torch.Tensor, a_adp: torch.Tensor, l_orig: int) -> torch.Tensor:
        # h_bnl: (B*N, H, L)
        z = torch.tanh(t_f(h_bnl)[:, :, :l_orig]) * torch.sigmoid(t_g(h_bnl)[:, :, :l_orig])
        last_step = z[:, :, -1]  # (B*N, H)
        b_times_n, hid = last_step.shape
        n = p_f.shape[0]
        b = b_times_n // n
        s_bn = last_step.reshape(b, n, hid)
        m_f = torch.einsum("ij,bjd->bid", p_f, s_bn)
        m_a = torch.einsum("ij,bjd->bid", a_adp, s_bn)
        g_out = F.relu(g_w(torch.cat([m_f, m_a], dim=-1)))  # (B, N, H)
        g_seq = g_out.unsqueeze(-1).expand(b, n, hid, l_orig).reshape(b * n, hid, l_orig)
        return h_bnl + self.drop(g_seq)

    def forward(self, x: torch.Tensor, p_f: torch.Tensor) -> torch.Tensor:
        # x: (B, L, N, 1)
        b, l, n, _ = x.shape
        h = self.in_proj(x).permute(0, 2, 3, 1).reshape(b * n, -1, l)  # (B*N, H, L)
        a_adp = self.adaptive_adj()
        h = self.block(h, self.t_filter1, self.t_gate1, self.g_w1, p_f, a_adp, l)
        h = self.block(h, self.t_filter2, self.t_gate2, self.g_w2, p_f, a_adp, l)
        last_feat = h[:, :, -1].reshape(b, n, -1)
        return self.out_fc(self.drop(last_feat)).squeeze(-1)  # (B, N)


def masked_mae_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask * torch.isfinite(target).float()
    denom = m.sum().clamp_min(1.0)
    return (torch.abs(pred - target) * m).sum() / denom


def train_and_eval(name: str, model: nn.Module, forward_fn, max_epochs: int = 80, patience: int = 12, lr: float = 3e-3, wd: float = 1e-2):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best_val = float("inf")
    best_state = None
    wait = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad()
        pred_tr = forward_fn(model, X_tr)
        loss_tr = masked_mae_loss(pred_tr, Y_tr, M_tr)
        loss_tr.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            pred_va = forward_fn(model, X_va)
            loss_va = masked_mae_loss(pred_va, Y_va, M_va).item()

        if loss_va < best_val - 1e-5:
            best_val = loss_va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        tr_mae_scaled = masked_mae_loss(forward_fn(model, X_tr), Y_tr, M_tr).item()
        va_mae_scaled = masked_mae_loss(forward_fn(model, X_va), Y_va, M_va).item()
        pred_te = inv_scale_arr(forward_fn(model, X_te).cpu().numpy())

    # Evaluate on all test windows and on raw-observed test targets
    te_mae = mean_absolute_error(Y_te_raw, pred_te)
    te_rmse = float(np.sqrt(mean_squared_error(Y_te_raw, pred_te)))
    valid = np.abs(Y_te_raw) > 1e-6
    te_mape = float(np.mean(np.abs((Y_te_raw[valid] - pred_te[valid]) / Y_te_raw[valid])) * 100.0)

    raw_m = M_te_raw > 0.5
    raw_mae = mean_absolute_error(Y_te_raw[raw_m], pred_te[raw_m]) if raw_m.any() else np.nan

    print(
        f"{name:20s} | EpStopped:{epoch:2d} | TrLoss:{tr_mae_scaled:.3f} | ValLoss:{va_mae_scaled:.3f} | "
        f"Test MAE/RMSE/MAPE: {te_mae:.3f} / {te_rmse:.3f} / {te_mape:.2f}% | RawObs MAE: {raw_mae:.3f}"
    )

print("\n=== SPATIO-TEMPORAL GRAPH MODELS (CHRONOLOGICAL SPLIT, REGULARIZED) ===")
train_and_eval("CompactSTGCN", CompactSTGCN(N, L, hidden=16, dropout=0.25).to(device), lambda m, x: m(x, A_sym))
train_and_eval("CompactDCRNN", CompactDCRNN(N, hidden_dim=16, k_steps=2, dropout=0.25).to(device), lambda m, x: m(x, P_fwd, P_bwd))
train_and_eval("CompactGraphWaveNet", CompactGraphWaveNet(N, hidden=16, emb_dim=4, dropout=0.25).to(device), lambda m, x: m(x, P_fwd))