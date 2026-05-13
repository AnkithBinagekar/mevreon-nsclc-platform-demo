import torch
import torch.nn as nn
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from neuralop.models import FNO

device = "cuda" if torch.cuda.is_available() else "cpu"
BASE_DIR = Path(__file__).resolve().parents[1]

# ---------- Load data ----------
df = pd.read_csv(BASE_DIR / "data_out" / "luad_features_with_imaging.csv")

# feature columns: omics + imaging
omics_cols = [c for c in df.columns if c.endswith("_expr")]
imaging_cols = [
    "tumor_volume_ml",
    "tumor_longest_diam_mm",
    "rad_firstorder_mean",
    "rad_glcm_entropy",
]
feature_cols = omics_cols + imaging_cols

X = df[feature_cols].values
t_pfi = df["pfi_days"].values
e_pfi = df["pfi_event"].values
patient_ids = df["patient_id"].values

# normalize PFS to [0,1]
T_MAX = 2000.0
t_norm = (t_pfi / T_MAX).clip(0.0, 1.0)

# scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_tr, X_val, t_tr, t_val, e_tr, e_val, id_tr, id_val = train_test_split(
    X_scaled, t_norm, e_pfi, patient_ids,
    test_size=0.2,
    random_state=42,
)

# ---------- Model definition ----------
class ParamFusionHead(nn.Module):
    def __init__(self, in_dim, hidden_dim=128, context_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.context = nn.Linear(hidden_dim, context_dim)

    def forward(self, x):
        h = self.net(x)
        z = self.context(h)
        return z

N_STEPS = 64
t_grid = torch.linspace(0.0, 1.0, steps=N_STEPS)[None, :, None]  # [1, T, 1]

CONTEXT_DIM = 32
IN_CHANNELS = 1 + CONTEXT_DIM  # time + context = 33

fusion = ParamFusionHead(
    in_dim=len(feature_cols),
    hidden_dim=128,
    context_dim=CONTEXT_DIM
).to(device)

# NOTE: in_channels must match IN_CHANNELS (33), FNO expects [B, C, L]
fno = FNO(
    n_modes=(16,),
    hidden_channels=64,
    in_channels=IN_CHANNELS,
    out_channels=1,
).to(device)

optimizer = torch.optim.Adam(
    list(fusion.parameters()) + list(fno.parameters()),
    lr=1e-3
)

def make_batch(Xb, tb, eb):
    """
    Xb: [B, F]
    tb: [B]
    eb: [B]
    Returns:
      fno_in: [B, C_in, T]  (channels first, for FNO)
      tb, eb
    """
    Xb = torch.tensor(Xb, dtype=torch.float32, device=device)
    tb = torch.tensor(tb, dtype=torch.float32, device=device)
    eb = torch.tensor(eb, dtype=torch.float32, device=device)

    # patient context
    z = fusion(Xb)    # [B, 32]

    B = Xb.shape[0]
    # time grid repeated per patient
    t_rep = t_grid.to(device).repeat(B, 1, 1)    # [B, T, 1]
    # context repeated across time
    z_rep = z[:, None, :].repeat(1, N_STEPS, 1)  # [B, T, 32]

    # concat along channel dim → [B, T, 33]
    fno_in = torch.cat([t_rep, z_rep], dim=-1)

    # IMPORTANT: FNO expects [B, C, L] = [batch, channels, length]
    fno_in = fno_in.permute(0, 2, 1).contiguous()  # [B, 33, T]

    return fno_in, tb, eb


def survival_nll(h_seq, t, e):
    """
    h_seq: [B, C_out, L] from neuralop FNO (C_out=1, L=T)
    t:     [B]  normalized event/censor time in [0,1]
    e:     [B]  event flag (1=progressed, 0=censored)
    """
    B, C, T = h_seq.shape          # C should be 1
    # Take the single output channel and squash to (0,1) for hazard
    h = torch.sigmoid(h_seq[:, 0, :])  # [B, T]

    dt = 1.0 / T

    # index of event/censor time on the grid
    idx = (t * (T - 1)).long().clamp(0, T - 1)  # [B]

    # cumulative hazard over time
    H = torch.cumsum(h * dt, dim=1)  # [B, T]

    # pick hazard and cumulative hazard at patient-specific time
    H_t = H[torch.arange(B), idx]    # [B]
    h_t = h[torch.arange(B), idx]    # [B]

    # discrete-time survival log-likelihood
    loglik = e * (torch.log(h_t + 1e-8) - H_t) + (1 - e) * (-H_t)
    return -loglik.mean()


def train_epoch():
    fusion.train(); fno.train()
    fno_in, tb, eb = make_batch(X_tr, t_tr, e_tr)  # [B, 33, T]
    h_seq = fno(fno_in)                            # [B, T, 1] (neuralop FNO)
    loss = survival_nll(h_seq, tb, eb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()

def eval_epoch():
    fusion.eval(); fno.eval()
    with torch.no_grad():
        fno_in, tb, eb = make_batch(X_val, t_val, e_val)
        h_seq = fno(fno_in)
        loss = survival_nll(h_seq, tb, eb)
    return loss.item()

for epoch in range(1, 51):
    tr_loss = train_epoch()
    if epoch % 5 == 0:
        val_loss = eval_epoch()
        print(f"Epoch {epoch:03d} | train NLL={tr_loss:.4f} | val NLL={val_loss:.4f}")

# ---------- Save model + split info ----------
out_dir = BASE_DIR / "data_out"
out_dir.mkdir(exist_ok=True)

torch.save({
    "fusion_state_dict": fusion.state_dict(),
    "fno_state_dict": fno.state_dict(),
    "feature_cols": feature_cols,
    "omics_cols": omics_cols,
    "imaging_cols": imaging_cols,
    "scaler_mean": scaler.mean_,
    "scaler_scale": scaler.scale_,
}, out_dir / "fno_survival_nsclc_omics_imaging.pt")

split_df = pd.DataFrame({
    "patient_id": list(id_tr) + list(id_val),
    "split":      ["train"] * len(id_tr) + ["val"] * len(id_val),
})
split_df.to_csv(out_dir / "luad_split_ids.csv", index=False)

print("Saved model + split info.")

