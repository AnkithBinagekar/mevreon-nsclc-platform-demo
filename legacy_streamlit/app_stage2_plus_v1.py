# app.py – Mevreon NSCLC PFS Demo (Streamlit) – Consolidated Stage-2-style UI
# Base: your working app.py (same artifacts)
# Adds: patient card header, molecular badges, risk assessment, compare panels, differences row,
#       and explicit labeling for dashed/dotted marker lines.

import math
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

t_grid = torch.linspace(0.0, 1.0, steps=N_STEPS)[None, :, None]  # [1, T, 1]
CONTEXT_DIM = 32
IN_CHANNELS = 1 + CONTEXT_DIM   # time + context

DEFAULT_MAX_COMPARE = 4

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

def _torch_load_compat(path: Path):
    """
    PyTorch 2.6 changed torch.load default weights_only=True.
    We load with weights_only=False for dict checkpoints created by our code.
    """
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        # older torch doesn't accept weights_only
        return torch.load(path, map_location=device)

def inject_css():
    st.markdown(
        """
<style>
.card {
  background: rgba(255,255,255,0.03);
  border: 1px solid rgba(255,255,255,0.12);
  border-radius: 14px;
  padding: 14px 14px 10px 14px;
  margin-bottom: 12px;
}
.subcard {
  background: rgba(255,255,255,0.02);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 14px;
  padding: 12px;
  margin-bottom: 12px;
}
.kpi-row { display:flex; gap:14px; flex-wrap:wrap; margin-top:6px; }
.kpi { padding: 6px 10px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.12); background: rgba(255,255,255,0.02); }
.kpi .k { font-size: 12px; opacity: 0.78; }
.kpi .v { font-size: 18px; font-weight: 700; margin-top: 2px; }

.pill {
  display:inline-block;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 650;
  border: 1px solid rgba(255,255,255,0.14);
  margin-right: 6px;
  margin-bottom: 6px;
  background: rgba(255,255,255,0.03);
}
.pill-red { color: #ffb4b4; border-color: rgba(255,80,80,0.38); background: rgba(255,80,80,0.12); }
.pill-green { color: #bfffd2; border-color: rgba(80,255,160,0.38); background: rgba(80,255,160,0.10); }
.pill-blue { color: #b7d6ff; border-color: rgba(80,160,255,0.38); background: rgba(80,160,255,0.12); }
.pill-orange { color: #ffd7b0; border-color: rgba(255,160,80,0.38); background: rgba(255,160,80,0.12); }
.pill-gray { color: rgba(255,255,255,0.80); border-color: rgba(255,255,255,0.18); background: rgba(255,255,255,0.05); }

.section-title { font-size: 16px; font-weight: 780; margin: 6px 0 10px 0; }
.muted { opacity: 0.78; font-size: 12px; }
hr { border-top: 1px solid rgba(255,255,255,0.12); }
</style>
        """,
        unsafe_allow_html=True,
    )

def _pill(text: str, tone: str) -> str:
    return f'<span class="pill pill-{tone}">{text}</span>'

def _fmt(x, nd=0):
    try:
        if x is None:
            return "—"
        if isinstance(x, str):
            return x
        if isinstance(x, (float, np.floating)) and (np.isnan(x) or np.isinf(x)):
            return "—"
        if nd == 0:
            return f"{float(x):.0f}"
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)

def _cohort_quantiles(df: pd.DataFrame, col: str):
    if col not in df.columns:
        return None
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(s) < 5:
        return None
    return {"p25": float(s.quantile(0.25)), "p50": float(s.quantile(0.5)), "p75": float(s.quantile(0.75))}

def _bucket(val, q, high="High", low="Low"):
    if q is None:
        return None
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if val >= q["p75"]:
        return high
    if val <= q["p25"]:
        return low
    return "Mid"

@st.cache_resource(show_spinner=False)
def load_model_and_data():
    # ----- Load feature table -----
    features_path = BASE_DIR / "data_out" / "luad_features_with_imaging.csv"
    df = pd.read_csv(features_path)
    df["patient_id"] = df["patient_id"].astype(str)

    # ----- Load checkpoint -----
    ckpt_path = BASE_DIR / "data_out" / "fno_survival_stage2_pfs_os.pt"
    ckpt = _torch_load_compat(ckpt_path)

    # Handle multiple possible checkpoint formats safely
    feature_cols = ckpt.get("feature_cols", None)
    if feature_cols is None:
        raise KeyError("Checkpoint missing 'feature_cols'. Please confirm you are using the expected .pt artifact.")

    omics_cols   = ckpt.get("omics_cols", [])
    imaging_cols = ckpt.get("imaging_cols", [])
    scaler_mean  = np.array(ckpt.get("scaler_mean"), dtype=np.float32)
    scaler_scale = np.array(ckpt.get("scaler_scale"), dtype=np.float32)

    fusion = ParamFusionHead(in_dim=len(feature_cols), hidden_dim=128, context_dim=CONTEXT_DIM).to(device)

    fno = FNO(
        n_modes=(16,),
        hidden_channels=64,
        in_channels=IN_CHANNELS,
        out_channels=1,
    ).to(device)

    # Most likely keys (your current working format)
    if "fusion_state_dict" in ckpt and "fno_state_dict" in ckpt:
        fusion.load_state_dict(ckpt["fusion_state_dict"])
        fno.load_state_dict(ckpt["fno_state_dict"])
    # Fallback: a single combined state_dict
    elif "state_dict" in ckpt:
        sd = ckpt["state_dict"]
        # Try common prefixes
        fusion_sd = {k.replace("fusion.", ""): v for k, v in sd.items() if k.startswith("fusion.")}
        fno_sd    = {k.replace("fno.", ""): v for k, v in sd.items() if k.startswith("fno.")}
        if len(fusion_sd) == 0 or len(fno_sd) == 0:
            raise KeyError("Checkpoint has 'state_dict' but missing 'fusion.'/'fno.' prefixes. Please share ckpt keys.")
        fusion.load_state_dict(fusion_sd)
        fno.load_state_dict(fno_sd)
    else:
        raise KeyError("Checkpoint missing expected state dict keys (fusion_state_dict/fno_state_dict or state_dict).")

    fusion.eval()
    fno.eval()

    cohort_median_pfs = float(pd.to_numeric(df.get("pfi_days", pd.Series([])), errors="coerce").dropna().median()) if "pfi_days" in df.columns else None
    cohort_median_os  = float(pd.to_numeric(df.get("os_days", pd.Series([])), errors="coerce").dropna().median()) if "os_days" in df.columns else None

    return df, fusion, fno, feature_cols, omics_cols, imaging_cols, scaler_mean, scaler_scale, cohort_median_pfs, cohort_median_os

def predict_survival_for_row(row, fusion, fno, feature_cols, scaler_mean, scaler_scale):
    """
    Returns:
      t_days: np.ndarray [T]
      S_pfs:  np.ndarray [T]
      h_np:   np.ndarray [T]
      median_pfs_days: float
      mean_pfs_days: float
      S_at_obs_pfs: float | None
    """
    x = row[feature_cols].values.astype("float32")[None, :]  # [1, F]
    x = np.nan_to_num(x, nan=0.0)

    x_scaled = (x - scaler_mean) / (scaler_scale + 1e-8)
    Xb = torch.tensor(x_scaled, dtype=torch.float32, device=device)  # [1, F]

    with torch.no_grad():
        z = fusion(Xb)  # [1, 32]

        B = 1
        t_rep = t_grid.to(device).repeat(B, 1, 1)          # [1, T, 1]
        z_rep = z[:, None, :].repeat(1, N_STEPS, 1)        # [1, T, 32]

        fno_in = torch.cat([t_rep, z_rep], dim=-1)         # [1, T, 33]
        fno_in = fno_in.permute(0, 2, 1).contiguous()      # [1, 33, T]

        h_seq = fno(fno_in)                                # [1, 1, T]
        h = torch.sigmoid(h_seq[:, 0, :])                  # [1, T]

        T = h.shape[1]
        dt = 1.0 / T
        H = torch.cumsum(h * dt, dim=1)
        S = torch.exp(-H)

        S_np = S[0].cpu().numpy()
        h_np = h[0].cpu().numpy()

        t_norm = t_grid[0, :, 0].cpu().numpy()
        t_days = t_norm * T_MAX

        below = np.where(S_np <= 0.5)[0]
        idx_median = int(below[0]) if len(below) > 0 else len(S_np) - 1
        median_pfs_days = float(t_days[idx_median])

        mean_pfs_days = float(np.trapz(S_np, t_days))

        # survival probability at observed PFS time (if present)
        S_at_obs = None
        if "pfi_days" in row.index and not pd.isna(row["pfi_days"]):
            obs = float(row["pfi_days"])
            S_at_obs = float(np.interp(obs, t_days, S_np))

    return t_days, S_np, h_np, median_pfs_days, mean_pfs_days, S_at_obs

def build_badges(df: pd.DataFrame, row: pd.Series, omics_cols: list, imaging_cols: list):
    badges = []

    # Prefer these if present (common, interpretable)
    preferred = []
    for c in ["CD274_expr", "IFNG_expr", "MKI67_expr", "VEGFA_expr", "EGFR_expr", "KRAS_expr", "TP53_expr", "STK11_expr"]:
        if c in row.index:
            preferred.append(c)

    # Imaging key features
    for c in ["tumor_volume_ml", "tumor_longest_diam_mm", "rad_SUVmax", "rad_entropy", "rad_sphericity"]:
        if c in row.index:
            preferred.append(c)

    # Deduplicate, keep within available
    preferred = [c for c in preferred if c in df.columns]
    preferred = preferred[:10]

    for col in preferred:
        val = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
        q = _cohort_quantiles(df, col)
        lvl = _bucket(val, q)
        if lvl is None:
            continue

        # Domain-friendly naming for a few columns
        label = col
        if col == "CD274_expr":
            label = "PD-L1 (CD274)"
        elif col == "MKI67_expr":
            label = "Prolif (MKI67)"
        elif col == "IFNG_expr":
            label = "Immune (IFNG)"
        elif col == "VEGFA_expr":
            label = "Angio (VEGFA)"
        elif col == "tumor_volume_ml":
            label = "Tumor burden"
        elif col == "tumor_longest_diam_mm":
            label = "Tumor diameter"

        # Tone mapping
        tone = "gray"
        if "tumor" in col or "MKI67" in col or "VEGFA" in col:
            # higher often worse (aggressive)
            tone = "red" if lvl == "High" else ("blue" if lvl == "Low" else "gray")
        elif col == "CD274_expr" or col == "IFNG_expr":
            # higher can indicate immune-visible
            tone = "green" if lvl == "High" else ("blue" if lvl == "Low" else "gray")
        else:
            tone = "orange" if lvl == "High" else ("blue" if lvl == "Low" else "gray")

        badges.append(_pill(f"{label}: {lvl}", tone))

    return badges

def risk_assessment(df: pd.DataFrame, row: pd.Series, median_pred_pfs: float, mean_pred_pfs: float, cohort_median_pfs: float | None):
    bullets = []

    # relative band
    if cohort_median_pfs is not None:
        if median_pred_pfs >= cohort_median_pfs:
            band = ("Lower-risk vs cohort", "green")
        else:
            band = ("Higher-risk vs cohort", "red")
    else:
        band = ("Risk band (prototype)", "orange")

    # 1) curve summary
    bullets.append(f"Predicted median PFS = {median_pred_pfs:.0f} d; predicted mean PFS (area under curve) = {mean_pred_pfs:.0f} d.")

    # 2) burden
    if "tumor_volume_ml" in df.columns and not pd.isna(row.get("tumor_volume_ml", np.nan)):
        q = _cohort_quantiles(df, "tumor_volume_ml")
        lvl = _bucket(float(row["tumor_volume_ml"]), q)
        if lvl == "High":
            bullets.append("High baseline tumor burden signal (relative to cohort) often aligns with shorter PFS.")
        elif lvl == "Low":
            bullets.append("Low baseline tumor burden signal (relative to cohort) supports longer PFS.")

    # 3) immune / PD-L1
    if "CD274_expr" in df.columns and not pd.isna(row.get("CD274_expr", np.nan)):
        q = _cohort_quantiles(df, "CD274_expr")
        lvl = _bucket(float(row["CD274_expr"]), q)
        if lvl == "High":
            bullets.append("PD-L1 expression is high (relative) → immune-visible phenotype signal.")
        elif lvl == "Low":
            bullets.append("PD-L1 expression is low (relative) → weaker immune-visible signal.")

    # 4) proliferation
    if "MKI67_expr" in df.columns and not pd.isna(row.get("MKI67_expr", np.nan)):
        q = _cohort_quantiles(df, "MKI67_expr")
        lvl = _bucket(float(row["MKI67_expr"]), q)
        if lvl == "High":
            bullets.append("Proliferation marker is high (relative) → aligns with more aggressive progression dynamics.")

    # 5) fallback
    if len(bullets) < 3:
        bullets.append("Model conditions survival curve on fused imaging + RNA + clinical features (not a single report field).")

    return band, bullets[:5]

def plot_curve(t_days, S_pfs, median_pred_pfs, obs_pfs=None, obs_os=None):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t_days, S_pfs, label="Predicted PFS survival S(t)")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("P(Progression-free)")
    ax.set_ylim(0, 1.05)

    # dashed = predicted median
    ax.axvline(median_pred_pfs, color="blue", linestyle="--", label="Predicted median PFS (S=0.5)")

    # dotted = observed markers
    if obs_pfs is not None and not (isinstance(obs_pfs, float) and np.isnan(obs_pfs)):
        ax.axvline(obs_pfs, color="orange", linestyle=":", label="Observed PFS time")
    if obs_os is not None and not (isinstance(obs_os, float) and np.isnan(obs_os)):
        ax.axvline(obs_os, color="purple", linestyle=":", label="Observed OS time")

    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    return fig

def top_differences(df: pd.DataFrame, a: pd.Series, b: pd.Series, omics_cols: list, imaging_cols: list, max_items=10):
    keys = []

    # prioritize interpretable columns
    for c in ["tumor_volume_ml", "tumor_longest_diam_mm", "CD274_expr", "IFNG_expr", "MKI67_expr", "VEGFA_expr", "EGFR_expr", "KRAS_expr", "TP53_expr", "STK11_expr"]:
        if c in df.columns:
            keys.append(c)

    # add a few more from known sets
    for c in (omics_cols[:6] if isinstance(omics_cols, list) else []):
        if c in df.columns and c not in keys:
            keys.append(c)
    for c in (imaging_cols[:6] if isinstance(imaging_cols, list) else []):
        if c in df.columns and c not in keys:
            keys.append(c)

    keys = keys[:max_items + 6]

    rows = []
    for col in keys:
        va = a.get(col, np.nan)
        vb = b.get(col, np.nan)
        va2 = pd.to_numeric(pd.Series([va]), errors="coerce").iloc[0]
        vb2 = pd.to_numeric(pd.Series([vb]), errors="coerce").iloc[0]
        if pd.isna(va2) and pd.isna(vb2):
            continue
        if (not pd.isna(va2)) and (not pd.isna(vb2)):
            rows.append({"Feature": col, "A": float(va2), "B": float(vb2), "Delta": float(vb2 - va2)})
        else:
            rows.append({"Feature": col, "A": _fmt(va2, 2), "B": _fmt(vb2, 2), "Delta": "—"})

    def score(r):
        d = r["Delta"]
        return abs(d) if isinstance(d, (float, int, np.floating, np.integer)) else 0.0

    rows = sorted(rows, key=score, reverse=True)[:max_items]
    return pd.DataFrame(rows)

# ---------------- Streamlit UI ----------------

def render_patient_panel(df, row, fusion, fno, feature_cols, scaler_mean, scaler_scale, cohort_median_pfs, cohort_median_os, omics_cols, imaging_cols, compact=False):
    t_days, S_pfs, h_seq, median_pred_pfs, mean_pred_pfs, S_at_obs = predict_survival_for_row(
        row, fusion, fno, feature_cols, scaler_mean, scaler_scale
    )

    # risk band vs cohort median
    if cohort_median_pfs is not None and median_pred_pfs >= cohort_median_pfs:
        risk_label = "Lower-risk (longer PFS)"
        risk_tone = "green"
    else:
        risk_label = "Higher-risk (shorter PFS)"
        risk_tone = "red"

    # Patient header card (best-effort: show if columns exist)
    pid = str(row.get("patient_id", "—"))
    age = row.get("age_at_dx_years", row.get("age_at_diagnosis", "—"))
    sex = row.get("gender", row.get("sex", "—"))
    stage = row.get("ajcc_pathologic_stage", row.get("ajcc_clinical_stage", row.get("tumor_stage", "—")))
    smoke = row.get("tobacco_smoking_status", "—")

    obs_pfs = row.get("pfi_days", np.nan)
    obs_os  = row.get("os_days", np.nan)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(f"### {pid}  ·  {_pill(risk_label, risk_tone)}", unsafe_allow_html=True)

    st.markdown(
        f"""
<div class="kpi-row">
  <div class="kpi"><div class="k">Pred median PFS</div><div class="v">{median_pred_pfs:.0f} d</div></div>
  <div class="kpi"><div class="k">Pred mean PFS</div><div class="v">{mean_pred_pfs:.0f} d</div></div>
  <div class="kpi"><div class="k">Observed PFS / OS</div><div class="v">{_fmt(obs_pfs,0)} / {_fmt(obs_os,0)} d</div></div>
  <div class="kpi"><div class="k">Cohort median PFS</div><div class="v">{_fmt(cohort_median_pfs,0)} d</div></div>
</div>
        """,
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="subcard">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Patient “card header”</div>', unsafe_allow_html=True)
        st.markdown(f"- **Age:** {_fmt(age,0)}")
        st.markdown(f"- **Sex:** {sex}")
        st.markdown(f"- **Stage:** {stage}")
        st.markdown(f"- **Smoking:** {smoke}")
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="subcard">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Treatment at-a-glance</div>', unsafe_allow_html=True)
        # If you later add tx flags, they'll auto-appear here
        tx_bits = []
        for col, lab in [("tx_had_surgery", "Surgery"), ("tx_had_radiation", "Radiation"), ("tx_had_pharma", "Systemic")]:
            if col in row.index and not pd.isna(row[col]) and int(row[col] or 0) == 1:
                tx_bits.append(lab)
        st.markdown(f"- **Treatments present:** {', '.join(tx_bits) if tx_bits else 'Not listed in this dataset'}")
        st.markdown("</div>", unsafe_allow_html=True)

    # Molecular badges
    st.markdown('<div class="subcard">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Molecular & Expression (badges)</div>', unsafe_allow_html=True)
    badges = build_badges(df, row, omics_cols, imaging_cols)
    if len(badges) == 0:
        st.markdown('<span class="muted">No badge-friendly fields found in this feature table.</span>', unsafe_allow_html=True)
    else:
        st.markdown("".join(badges), unsafe_allow_html=True)
        st.markdown('<div class="muted">Badges use cohort quantiles to avoid unit debates; “High/Low” is relative to this cohort.</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Curve
    fig = plot_curve(
        t_days, S_pfs, median_pred_pfs,
        obs_pfs if "pfi_days" in row.index else None,
        obs_os if "os_days" in row.index else None,
    )
    st.pyplot(fig, use_container_width=True)
    st.caption("Dashed line = predicted median (S(t)=0.5). Dotted lines = observed PFS/OS from dataset tables (reference markers).")

    # Risk box
    (band_text, band_tone), bullets = risk_assessment(df, row, median_pred_pfs, mean_pred_pfs, cohort_median_pfs)
    st.markdown('<div class="subcard">', unsafe_allow_html=True)
    st.markdown(f'<div class="section-title">Risk Assessment {_pill(band_text, band_tone)}</div>', unsafe_allow_html=True)

    # Add one “direct comparability” metric to defuse VC/Pharma confusion:
    if S_at_obs is not None:
        st.markdown(f"- At the **observed PFS time**, predicted S(t_observed) = **{S_at_obs:.2f}** (model confidence at that point).")

    for b in bullets[:5]:
        st.markdown(f"- {b}")
    st.markdown("</div>", unsafe_allow_html=True)

    if not compact:
        # Feature snapshot tables (keep from your original)
        st.markdown("#### Feature Snapshot (from artifacts)")
        t1, t2 = st.columns(2)
        with t1:
            st.markdown("**Molecular / Omics (subset)**")
            omics_dict = {c: float(row[c]) for c in omics_cols if c in row.index}
            st.dataframe(pd.DataFrame({"Feature": list(omics_dict.keys()), "Value": list(omics_dict.values())}), use_container_width=True, hide_index=True)
        with t2:
            st.markdown("**Imaging-derived features**")
            img_dict = {c: float(row[c]) for c in imaging_cols if c in row.index}
            st.dataframe(pd.DataFrame({"Feature": list(img_dict.keys()), "Value": list(img_dict.values())}), use_container_width=True, hide_index=True)

    st.markdown("</div>", unsafe_allow_html=True)

def main():
    df, fusion, fno, feature_cols, omics_cols, imaging_cols, scaler_mean, scaler_scale, cohort_median_pfs, cohort_median_os = load_model_and_data()

    st.set_page_config(page_title="Mevreon NSCLC PFS Twin", layout="wide", initial_sidebar_state="expanded")
    inject_css()

    st.title("Mevreon NSCLC Digital Twin – PFS Demo (Stage-2 UX)")
    st.caption("This demo surfaces structured evidence (omics + imaging + clinical fields) alongside a survival probability curve.")

    st.sidebar.header("Mode")
    mode = st.sidebar.radio("View", ["Single patient", "Compare patients"], index=0)

    # Patient list
    patient_ids = sorted(df["patient_id"].unique())
    search = st.sidebar.text_input("Search patient_id contains", value="")
    if search.strip():
        patient_ids = [p for p in patient_ids if search.strip().lower() in p.lower()]
    if len(patient_ids) == 0:
        st.sidebar.warning("No patients match your search.")
        st.stop()

    if mode == "Single patient":
        st.sidebar.header("Patient Selector")
        selected_id = st.sidebar.selectbox("Choose a patient_id", patient_ids, index=0)
        row = df[df["patient_id"] == selected_id].iloc[0]

        render_patient_panel(
            df, row, fusion, fno, feature_cols, scaler_mean, scaler_scale,
            cohort_median_pfs, cohort_median_os, omics_cols, imaging_cols, compact=False
        )

    else:
        st.sidebar.header("Compare")
        selected = st.sidebar.multiselect(
            f"Select up to {DEFAULT_MAX_COMPARE} patients",
            patient_ids,
            default=patient_ids[: min(2, len(patient_ids))]
        )
        if len(selected) == 0:
            st.stop()
        if len(selected) > DEFAULT_MAX_COMPARE:
            st.sidebar.warning(f"Showing first {DEFAULT_MAX_COMPARE}.")
            selected = selected[:DEFAULT_MAX_COMPARE]

        rows = [df[df["patient_id"] == pid].iloc[0] for pid in selected]

        st.markdown("### Patient panels")
        for i in range(0, len(rows), 2):
            cols = st.columns(2)
            for j in range(2):
                idx = i + j
                if idx >= len(rows):
                    continue
                with cols[j]:
                    render_patient_panel(
                        df, rows[idx], fusion, fno, feature_cols, scaler_mean, scaler_scale,
                        cohort_median_pfs, cohort_median_os, omics_cols, imaging_cols, compact=True
                    )

        # Differences row (first two)
        if len(rows) >= 2:
            st.markdown("### Differences (top deltas) — first two selected patients")
            delta = top_differences(df, rows[0], rows[1], omics_cols, imaging_cols, max_items=10)
            st.dataframe(delta, use_container_width=True, hide_index=True)
            st.caption("These are the most demo-relevant deltas (omics + tumor burden) driving different curve shapes.")

if __name__ == "__main__":
    main()
