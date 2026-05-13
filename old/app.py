# app.py – Mevreon NSCLC PFS Demo (Streamlit)

import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
from neuralop.models import FNO

import matplotlib.pyplot as plt
import streamlit as st

# ---------------- Global config ----------------

device = "cuda" if torch.cuda.is_available() else "cpu"
BASE_DIR = Path(__file__).resolve().parent

T_MAX = 2000.0        # max horizon in days (must match training)
N_STEPS = 64          # time steps in survival curve (must match training)

# time grid [0,1] as tensor; will be reused at inference
t_grid = torch.linspace(0.0, 1.0, steps=N_STEPS)[None, :, None]  # [1, T, 1]
CONTEXT_DIM = 32
IN_CHANNELS = 1 + CONTEXT_DIM   # time + context

# ---------------- Model definitions ----------------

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


@st.cache_resource(show_spinner=False)
def load_model_and_data():
    # ----- Load feature table -----
    features_path = BASE_DIR / "data_out" / "luad_features_with_imaging.csv"
    df = pd.read_csv(features_path)

    # ----- Load checkpoint -----
    ckpt_path = BASE_DIR / "data_out" / "fno_survival_nsclc_omics_imaging.pt"
    ckpt = torch.load(ckpt_path, map_location=device)

    feature_cols = ckpt["feature_cols"]
    omics_cols   = ckpt["omics_cols"]
    imaging_cols = ckpt["imaging_cols"]
    scaler_mean  = ckpt["scaler_mean"]
    scaler_scale = ckpt["scaler_scale"]

    fusion = ParamFusionHead(
        in_dim=len(feature_cols),
        hidden_dim=128,
        context_dim=CONTEXT_DIM,
    ).to(device)
    fusion.load_state_dict(ckpt["fusion_state_dict"])

    fno = FNO(
        n_modes=(16,),
        hidden_channels=64,
        in_channels=IN_CHANNELS,
        out_channels=1,
    ).to(device)
    fno.load_state_dict(ckpt["fno_state_dict"])

    fusion.eval()
    fno.eval()

    # cohort median PFS in days (for risk band)
    if "pfi_days" in df.columns:
        cohort_median_pfs = float(df["pfi_days"].median())
    else:
        cohort_median_pfs = None

    return (
        df,
        fusion,
        fno,
        feature_cols,
        omics_cols,
        imaging_cols,
        scaler_mean,
        scaler_scale,
        cohort_median_pfs,
    )


def predict_survival_for_row(
    row,
    fusion,
    fno,
    feature_cols,
    scaler_mean,
    scaler_scale,
):
    """
    Compute survival curve + median PFS for a single patient row.

    Returns:
      t_days:           np.ndarray [T]
      S_pfs:            np.ndarray [T]
      h_seq_np:         np.ndarray [T]
      median_pfs_days:  float
    """
    # ----- 1) feature vector in correct order -----
    x = row[feature_cols].values.astype("float32")[None, :]  # [1, F]

    # ----- 2) scale like training -----
    x_scaled = (x - scaler_mean) / scaler_scale
    Xb = torch.tensor(x_scaled, dtype=torch.float32, device=device)  # [1, F]

    with torch.no_grad():
        # ----- 3) context embedding -----
        z = fusion(Xb)                 # [1, 32]

        B = 1
        # time grid per batch
        t_rep = t_grid.to(device).repeat(B, 1, 1)          # [1, T, 1]
        # repeat context across time
        z_rep = z[:, None, :].repeat(1, N_STEPS, 1)        # [1, T, 32]

        # concat channels → [1, T, 33]
        fno_in = torch.cat([t_rep, z_rep], dim=-1)

        # FNO expects [B, C, L] = [batch, channels, length]
        fno_in = fno_in.permute(0, 2, 1).contiguous()      # [1, 33, T]

        # ----- 4) FNO → hazard sequence -----
        h_seq = fno(fno_in)          # [1, 1, T]
        h = torch.sigmoid(h_seq[:, 0, :])   # [1, T]

        # ----- 5) survival curve -----
        T = h.shape[1]
        dt = 1.0 / T
        H = torch.cumsum(h * dt, dim=1)     # [1, T]
        S = torch.exp(-H)                   # [1, T]

        S_np = S[0].cpu().numpy()           # [T]
        h_np = h[0].cpu().numpy()           # [T]

        # time axis (days)
        t_norm = t_grid[0, :, 0].cpu().numpy()  # [T]
        t_days = t_norm * T_MAX

        # ----- 6) predicted median PFS -----
        below = np.where(S_np <= 0.5)[0]
        if len(below) > 0:
            idx_median = int(below[0])
        else:
            idx_median = len(S_np) - 1
        median_pfs_days = float(t_days[idx_median])

    return t_days, S_np, h_np, median_pfs_days


# ---------------- Streamlit UI ----------------

def main():
    (
        df,
        fusion,
        fno,
        feature_cols,
        omics_cols,
        imaging_cols,
        scaler_mean,
        scaler_scale,
        cohort_median_pfs,
    ) = load_model_and_data()

    st.set_page_config(
        page_title="Mevreon NSCLC PFS Twin",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("Mevreon NSCLC Digital Twin – PFS Demo")

    # -------- Sidebar: patient selector --------
    st.sidebar.header("Patient Selector")
    patient_ids = sorted(df["patient_id"].unique())
    selected_id = st.sidebar.selectbox("Choose a patient_id", patient_ids)

    row = df[df["patient_id"] == selected_id].iloc[0]

    # -------- Top row: quick facts --------
    col1, col2, col3 = st.columns(3)
    col1.metric("Patient ID", selected_id)
    if "pfi_days" in row:
        col2.metric("Observed PFS (days)", f"{row['pfi_days']:.0f}")
    if "os_days" in row:
        col3.metric("Observed OS (days)", f"{row['os_days']:.0f}")

    # -------- Compute survival curve --------
    t_days, S_pfs, h_seq, median_pred_pfs = predict_survival_for_row(
        row,
        fusion,
        fno,
        feature_cols,
        scaler_mean,
        scaler_scale,
    )

    # Risk band vs cohort median
    risk_label = "High-risk (shorter PFS)"
    risk_color = "red"
    if cohort_median_pfs is not None and median_pred_pfs >= cohort_median_pfs:
        risk_label = "Lower-risk (longer PFS)"
        risk_color = "green"

    st.subheader("Model Prediction")
    st.markdown(
        f"**Predicted median PFS:** `{median_pred_pfs:.0f}` days  "
        + (
            f" &nbsp; | &nbsp; **Cohort median PFS:** `{cohort_median_pfs:.0f}` days"
            if cohort_median_pfs is not None
            else ""
        )
    )
    st.markdown(f"**Risk band:** :{risk_color}[{risk_label}]")

    # -------- Plot survival curve + events --------
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t_days, S_pfs, label="Predicted PFS survival S(t)")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("P(Progression-free)")
    ax.set_ylim(0, 1.05)

    # vertical line at predicted median
    ax.axvline(median_pred_pfs, color="blue", linestyle="--", label="Predicted median PFS")

    # vertical lines for observed PFS / OS if available
    if "pfi_days" in row and not np.isnan(row["pfi_days"]):
        ax.axvline(row["pfi_days"], color="orange", linestyle=":", label="Observed PFS time")
    if "os_days" in row and not np.isnan(row["os_days"]):
        ax.axvline(row["os_days"], color="purple", linestyle=":", label="Observed OS time")

    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

    # -------- Show feature breakdown --------
    st.subheader("Feature Snapshot for Selected Patient")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Molecular / Omics (subset)**")
        omics_dict = {c: float(row[c]) for c in omics_cols if c in row.index}
        st.dataframe(
            pd.DataFrame(
                {
                    "Feature": list(omics_dict.keys()),
                    "Value": list(omics_dict.values()),
                }
            )
        )

    with c2:
        st.markdown("**Imaging-derived features**")
        img_dict = {c: float(row[c]) for c in imaging_cols if c in row.index}
        st.dataframe(
            pd.DataFrame(
                {
                    "Feature": list(img_dict.keys()),
                    "Value": list(img_dict.values()),
                }
            )
        )

    # -------- Text summary --------
    st.subheader("Clinical-style Summary")
    summary_lines = [
        f"- **Predicted PFS**: ~{median_pred_pfs:.0f} days (vs cohort median {cohort_median_pfs:.0f} days)"
        if cohort_median_pfs is not None
        else f"- **Predicted PFS**: ~{median_pred_pfs:.0f} days",
        f"- **Risk classification**: {risk_label}",
        "- **Curve interpretation**: higher curve = longer progression-free survival; a rapid drop indicates higher risk.",
        "- Use this as a *decision-support* signal only; it is *not* a replacement for clinical judgment.",
    ]
    st.markdown("\n".join(summary_lines))


if __name__ == "__main__":
    main()

