# app.py – Mevreon NSCLC Stage-2 Demo UI (Streamlit)
# Shows: patient list, imaging + omics + MAF + clinical/biospecimen, and FNO-predicted PFS/OS curves

import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
from neuralop.models import FNO

import matplotlib.pyplot as plt
import streamlit as st

device = "cuda" if torch.cuda.is_available() else "cpu"
BASE_DIR = Path(__file__).resolve().parent

DATA_CSV  = BASE_DIR / "data_out" / "luad_features_stage2.csv"
SPLIT_CSV = BASE_DIR / "data_out" / "luad_split_ids.csv"
CKPT_PATH = BASE_DIR / "data_out" / "fno_survival_stage2_pfs_os.pt"

# ---------------- Models ----------------

class ParamFusionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128, context_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.context = nn.Linear(hidden_dim, context_dim)

    def forward(self, x):
        return self.context(self.net(x))

@st.cache_resource(show_spinner=False)
def load_models():
    ckpt = torch.load(CKPT_PATH, map_location=device)
    feature_cols = ckpt["feature_cols"]
    context_dim  = ckpt.get("context_dim", 32)
    n_steps      = ckpt.get("n_steps", 64)

    fusion = ParamFusionHead(in_dim=len(feature_cols), hidden_dim=128, context_dim=context_dim).to(device)
    fno = FNO(
        n_modes=(16,),
        hidden_channels=64,
        in_channels=1 + context_dim,
        out_channels=2,
        n_layers=4
    ).to(device)

    fusion.load_state_dict(ckpt["fusion_state_dict"])
    fno.load_state_dict(ckpt["fno_state_dict"])
    fusion.eval(); fno.eval()

    scaler_mean = np.array(ckpt["scaler_mean"], dtype=np.float32)
    scaler_scale= np.array(ckpt["scaler_scale"], dtype=np.float32)
    tmax_pfs = float(ckpt.get("tmax_pfs", 2500.0))
    tmax_os  = float(ckpt.get("tmax_os", 4000.0))

    return fusion, fno, feature_cols, scaler_mean, scaler_scale, tmax_pfs, tmax_os, context_dim, n_steps

@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv(DATA_CSV)
    split = pd.read_csv(SPLIT_CSV) if SPLIT_CSV.exists() else pd.DataFrame(columns=["patient_id","split"])
    df = df.merge(split, on="patient_id", how="left")
    df["split"] = df["split"].fillna("unknown")
    return df

def standardize(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (x - mean) / (scale + 1e-8)

@torch.no_grad()
def predict_curves(row: pd.Series):
    fusion, fno, feature_cols, mean, scale, tmax_pfs, tmax_os, context_dim, n_steps = load_models()

    x = row.reindex(feature_cols).values.astype(np.float32)
    x = np.nan_to_num(x, nan=0.0)
    x = standardize(x, mean, scale)[None, :]  # [1, F]

    xb = torch.tensor(x, device=device)
    z = fusion(xb)  # [1, C]

    t_grid = torch.linspace(0.0, 1.0, steps=n_steps, device=device)[None, :, None]  # [1,T,1]
    z_rep  = z[:, None, :].repeat(1, n_steps, 1)                                     # [1,T,C]
    fno_in = torch.cat([t_grid, z_rep], dim=-1).permute(0,2,1).contiguous()          # [1,1+C,T]

    out = fno(fno_in)                          # [1,2,T]
    h_pfs = torch.sigmoid(out[:,0,:])[0].cpu().numpy()
    h_os  = torch.sigmoid(out[:,1,:])[0].cpu().numpy()

    def to_survival(h):
        dt = 1.0 / len(h)
        H = np.cumsum(h * dt)
        S = np.exp(-H)
        return S

    S_pfs = to_survival(h_pfs)
    S_os  = to_survival(h_os)
    t = np.linspace(0.0, 1.0, n_steps)
    t_pfs_days = t * tmax_pfs
    t_os_days  = t * tmax_os

    def median_time(t_days, S):
        idx = np.where(S <= 0.5)[0]
        return float(t_days[idx[0]]) if len(idx) else float(t_days[-1])

    return {
        "t_pfs_days": t_pfs_days, "S_pfs": S_pfs, "median_pfs": median_time(t_pfs_days, S_pfs),
        "t_os_days":  t_os_days,  "S_os":  S_os,  "median_os":  median_time(t_os_days, S_os),
    }

def one_line(text: str) -> str:
    return " ".join(str(text).split())

def risk_label(median_pfs: float) -> str:
    if median_pfs < 365:
        return "High risk"
    if median_pfs < 900:
        return "Medium risk"
    return "Lower risk"

def build_comparison_table(rows: list[pd.Series], preds: list[dict]) -> pd.DataFrame:
    out = []
    for r, p in zip(rows, preds):
        out.append({
            "patient_id": r["patient_id"],
            "split": r.get("split",""),
            "Observed PFS (days)": r.get("pfi_days", np.nan),
            "Pred Median PFS (days)": p["median_pfs"],
            "Observed OS (days)": r.get("os_days", np.nan),
            "Pred Median OS (days)": p["median_os"],
            "TMB proxy": r.get("tmb_proxy", np.nan),
            "PD-L1 expr (CD274)": r.get("CD274_expr", np.nan),
            "Tumor volume (ml)": r.get("tumor_volume_ml", np.nan),
        })
    return pd.DataFrame(out)

def main():
    st.set_page_config(page_title="Mevreon NSCLC Stage-2 Demo", layout="wide")
    st.title("Mevreon NSCLC Stage-2 Digital Twin Demo")
    st.caption("TCGA-LUAD prototype: imaging + omics + MAF + clinical/biospecimen → predicted PFS/OS risk curves")

    df = load_data()

    # ---- Sidebar: selection ----
    st.sidebar.header("Patients")
    all_ids = df["patient_id"].astype(str).tolist()

    mode = st.sidebar.radio("View mode", ["Single patient", "Compare patients"], index=0)
    if mode == "Single patient":
        pid = st.sidebar.selectbox("Select patient", all_ids, index=0)
        sel = df[df["patient_id"] == pid].iloc[0]
        preds = [predict_curves(sel)]
        rows  = [sel]
    else:
        pids = st.sidebar.multiselect("Select up to 4 patients", all_ids, default=all_ids[:min(2,len(all_ids))])
        if len(pids) == 0:
            st.stop()
        if len(pids) > 4:
            st.sidebar.warning("Select at most 4 for a clean demo view.")
            pids = pids[:4]
        rows = [df[df["patient_id"] == p].iloc[0] for p in pids]
        preds = [predict_curves(r) for r in rows]

    # ---- Top KPIs & explanation ----
    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Selected patients", f"{len(rows)}")
    kpi_cols[1].metric("Model scope", "PFS + OS")
    kpi_cols[2].metric("Data modalities", "CT radiomics + RNA + MAF + clinical")
    kpi_cols[3].metric("Split tags", ", ".join(sorted(set([str(r.get('split','')) for r in rows]))))

    st.divider()

    # ---- Curves ----
    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("Predicted survival curves")
        fig = plt.figure()
        ax = fig.add_subplot(111)
        for r, p in zip(rows, preds):
            ax.plot(p["t_pfs_days"], p["S_pfs"], label=f"{r['patient_id']} PFS")
        ax.set_xlabel("Days")
        ax.set_ylabel("Survival probability")
        ax.set_title("Progression-Free Survival (PFS)")
        ax.legend()
        st.pyplot(fig, use_container_width=True)

        fig2 = plt.figure()
        ax2 = fig2.add_subplot(111)
        for r, p in zip(rows, preds):
            ax2.plot(p["t_os_days"], p["S_os"], label=f"{r['patient_id']} OS")
        ax2.set_xlabel("Days")
        ax2.set_ylabel("Survival probability")
        ax2.set_title("Overall Survival (OS)")
        ax2.legend()
        st.pyplot(fig2, use_container_width=True)

    with right:
        st.subheader("Demo narrative (for VC/Pharma)")
        if mode == "Single patient":
            p = preds[0]
            st.markdown("\n".join([
                f"- **Predicted median PFS:** ~{p['median_pfs']:.0f} days",
                f"- **Predicted median OS:** ~{p['median_os']:.0f} days",
                f"- **Risk tier:** {risk_label(p['median_pfs'])}",
                "- **Interpretation:** a faster drop means higher risk of progression/death.",
                "- **Why it matters:** the platform fuses multi-modal evidence into a single, explainable patient profile and forecasts outcomes under uncertainty."
            ]))
        else:
            st.markdown("- **Compare mode:** the curves show how risk differs across patients given different imaging + molecular profiles.")
            st.dataframe(build_comparison_table(rows, preds), use_container_width=True, hide_index=True)

    st.divider()

    # ---- Patient profile tabs ----
    tabs = st.tabs(["Imaging features", "Omics (RNA) + Signatures", "Mutations (MAF)", "Clinical + Biospecimen", "One-page profile"])
    # 1) Imaging
    with tabs[0]:
        cols = [c for c in df.columns if c.startswith("tumor_") or c.startswith("rad_")]
        show = pd.DataFrame([r[["patient_id","split"] + cols].to_dict() for r in rows])
        st.dataframe(show, use_container_width=True, hide_index=True)

    # 2) Omics
    with tabs[1]:
        gene_cols = [c for c in df.columns if c.endswith("_expr")]
        sig_cols  = [c for c in df.columns if c.startswith("sig_")]
        keep = ["patient_id","split"] + sig_cols + [c for c in ["EGFR_expr","KRAS_expr","STK11_expr","TP53_expr","CD274_expr","MKI67_expr","VEGFA_expr","IFNG_expr"] if c in df.columns]
        show = pd.DataFrame([r[keep].to_dict() for r in rows])
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.caption("For TCGA STAR counts, expression is TPM-unstranded when available.")

    # 3) MAF
    with tabs[2]:
        mut_cols = [c for c in df.columns if c.startswith("mut_")]
        keep = ["patient_id","split"] + [c for c in ["tmb_proxy","maf_mut_count_nonsyn"] if c in df.columns] + mut_cols
        show = pd.DataFrame([r[keep].to_dict() for r in rows])
        st.dataframe(show, use_container_width=True, hide_index=True)

    # 4) Clinical + biospecimen
    with tabs[3]:
        clin_cols = [c for c in df.columns if c.startswith("ajcc_") or c in {"gender","race","ethnicity","age_at_dx_years","tobacco_smoking_status","tumor_grade","histology"}]
        bio_cols  = [c for c in df.columns if c.startswith("bio_")]
        tx_cols   = [c for c in df.columns if c.startswith("tx_")]
        keep = ["patient_id","split"] + clin_cols + tx_cols + bio_cols
        show = pd.DataFrame([r[keep].to_dict() for r in rows])
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.caption("TCGA treatment fields are sparse; we use reliable presence flags (pharma/radiation/surgery) and counts.")

    # 5) One-page profile
    with tabs[4]:
        for r, p in zip(rows, preds):
            st.markdown(f"### {r['patient_id']}  ({r.get('split','')})")
            st.markdown(f"- **Observed PFS:** {r.get('pfi_days', np.nan)} days | **Observed OS:** {r.get('os_days', np.nan)} days")
            st.markdown(f"- **Predicted median PFS:** ~{p['median_pfs']:.0f} days | **Predicted median OS:** ~{p['median_os']:.0f} days | **Risk:** {risk_label(p['median_pfs'])}")
            st.markdown(f"- **Tumor volume (CT radiomics):** {r.get('tumor_volume_ml', np.nan)} ml; **Longest diameter:** {r.get('tumor_longest_diam_mm', np.nan)} mm")
            st.markdown(f"- **Molecular:** EGFR mut={int(r.get('mut_EGFR',0))}, KRAS mut={int(r.get('mut_KRAS',0))}, STK11 mut={int(r.get('mut_STK11',0))}, TP53 mut={int(r.get('mut_TP53',0))}; TMB proxy={r.get('tmb_proxy', np.nan)}")
            st.markdown(f"- **Immune/PD-L1:** CD274 expr={r.get('CD274_expr', np.nan)}; sig_immune_ifn={r.get('sig_immune_ifn', np.nan)}")
            st.markdown(f"- **Clinical:** stage={r.get('ajcc_pathologic_stage','')}; smoking={r.get('tobacco_smoking_status','')}; age={r.get('age_at_dx_years', np.nan)}")
            st.markdown("---")

    st.info("Demo note: This is a TCGA-LUAD prototype. For a trial-grade product, we need longitudinal imaging and curated therapy timelines; this UI is designed to show the *fusion and forecasting workflow* end-to-end.")

if __name__ == "__main__":
    main()
