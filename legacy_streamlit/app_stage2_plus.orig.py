# app_stage2_plus.py – Mevreon NSCLC Stage-2 Demo UI (Streamlit)
# Adds: patient header card, badges, risk assessment, observed markers, compare panels + deltas
# Uses SAME training artifacts as app.py (Stage-2): data_out/luad_features_stage2.csv + checkpoint .pt

import math
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
from neuralop.models import FNO

import matplotlib.pyplot as plt
import streamlit as st

# -------------------- Config --------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
BASE_DIR = Path(__file__).resolve().parent

DATA_CSV  = BASE_DIR / "data_out" / "luad_features_with_imaging.csv"
SPLIT_CSV = BASE_DIR / "data_out" / "luad_split_ids.csv"
CKPT_PATH = BASE_DIR / "data_out" / "fno_survival_stage2_pfs_os.pt"

DEFAULT_MAX_COMPARE = 4

# -------------------- Models --------------------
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

def _torch_load_compat(path: Path):
    """
    PyTorch 2.6+ changed torch.load default to weights_only=True.
    We keep this robust across versions. This is safe here because the checkpoint is produced by your training.
    """
    try:
        # PyTorch >=2.0 may accept weights_only; older versions will raise TypeError.
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)

@st.cache_resource(show_spinner=False)
def load_models():
    ckpt = _torch_load_compat(CKPT_PATH)

    feature_cols = ckpt["feature_cols"]
    context_dim  = int(ckpt.get("context_dim", 32))
    n_steps      = int(ckpt.get("n_steps", 64))

    fusion = ParamFusionHead(in_dim=len(feature_cols), hidden_dim=128, context_dim=context_dim).to(device)
    fno = FNO(
        n_modes=(16,),
        hidden_channels=64,
        in_channels=1 + context_dim,
        out_channels=2,   # [hazard_pfs, hazard_os]
        n_layers=4
    ).to(device)

    fusion.load_state_dict(ckpt["fusion_state_dict"])
    fno.load_state_dict(ckpt["fno_state_dict"])
    fusion.eval()
    fno.eval()

    scaler_mean  = np.array(ckpt["scaler_mean"], dtype=np.float32)
    scaler_scale = np.array(ckpt["scaler_scale"], dtype=np.float32)

    tmax_pfs = float(ckpt.get("tmax_pfs", 2500.0))
    tmax_os  = float(ckpt.get("tmax_os",  4000.0))

    return fusion, fno, feature_cols, scaler_mean, scaler_scale, tmax_pfs, tmax_os, context_dim, n_steps

@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv(DATA_CSV)
    split = pd.read_csv(SPLIT_CSV) if SPLIT_CSV.exists() else pd.DataFrame(columns=["patient_id","split"])
    df = df.merge(split, on="patient_id", how="left")
    df["split"] = df["split"].fillna("unknown")

    # Helpful: keep a stable patient_id string type
    df["patient_id"] = df["patient_id"].astype(str)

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

    out = fno(fno_in)  # [1,2,T]
    h_pfs = torch.sigmoid(out[:, 0, :])[0].cpu().numpy()
    h_os  = torch.sigmoid(out[:, 1, :])[0].cpu().numpy()

    def to_survival(h):
        dt = 1.0 / len(h)
        H = np.cumsum(h * dt)
        S = np.exp(-H)
        return S

    def median_time(t_days, S):
        idx = np.where(S <= 0.5)[0]
        return float(t_days[idx[0]]) if len(idx) else float(t_days[-1])

    def mean_time(t_days, S):
        # E[T] ≈ ∫ S(t) dt via trapezoid rule
        return float(np.trapz(S, t_days))

    S_pfs = to_survival(h_pfs)
    S_os  = to_survival(h_os)

    t = np.linspace(0.0, 1.0, n_steps)
    t_pfs_days = t * tmax_pfs
    t_os_days  = t * tmax_os

    return {
        "t_pfs_days": t_pfs_days,
        "S_pfs": S_pfs,
        "median_pfs": median_time(t_pfs_days, S_pfs),
        "mean_pfs": mean_time(t_pfs_days, S_pfs),
        "t_os_days": t_os_days,
        "S_os": S_os,
        "median_os": median_time(t_os_days, S_os),
        "mean_os": mean_time(t_os_days, S_os),
    }

# -------------------- UI helpers --------------------
def _exists(row: pd.Series, col: str) -> bool:
    return col in row.index and not (pd.isna(row[col]))

def _fmt_num(x, nd=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    if isinstance(x, (np.floating, float, int, np.integer)):
        if nd == 0:
            return f"{float(x):.0f}"
        return f"{float(x):.{nd}f}"
    return str(x)

def _cohort_quantiles(df: pd.DataFrame, col: str):
    if col not in df.columns:
        return None
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(s) < 5:
        return None
    return {
        "p25": float(s.quantile(0.25)),
        "p50": float(s.quantile(0.50)),
        "p75": float(s.quantile(0.75)),
    }

def _level_from_quantiles(val: float, q: dict, high_label="High", low_label="Low"):
    if q is None or val is None or np.isnan(val):
        return None
    if val >= q["p75"]:
        return high_label
    if val <= q["p25"]:
        return low_label
    return "Mid"

def _pill(label: str, tone: str):
    # tone: red/green/blue/orange/gray
    return f'<span class="pill pill-{tone}">{label}</span>'

def inject_css():
    st.markdown(
        """
<style>
.card {
  background: rgba(255,255,255,0.03);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 14px;
  padding: 14px 14px 10px 14px;
}
.subcard {
  background: rgba(255,255,255,0.02);
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 14px;
  padding: 12px;
}
.kpi-row { display:flex; gap:18px; flex-wrap:wrap; margin-top:6px; }
.kpi { padding: 6px 10px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.10); background: rgba(255,255,255,0.02); }
.kpi .k { font-size: 12px; opacity: 0.75; }
.kpi .v { font-size: 18px; font-weight: 700; margin-top: 2px; }

.pill {
  display:inline-block;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  border: 1px solid rgba(255,255,255,0.12);
  margin-right: 6px;
  margin-bottom: 6px;
  background: rgba(255,255,255,0.03);
}
.pill-red { color: #ffb4b4; border-color: rgba(255,80,80,0.35); background: rgba(255,80,80,0.12); }
.pill-green { color: #bfffd2; border-color: rgba(80,255,160,0.35); background: rgba(80,255,160,0.10); }
.pill-blue { color: #b7d6ff; border-color: rgba(80,160,255,0.35); background: rgba(80,160,255,0.12); }
.pill-orange { color: #ffd7b0; border-color: rgba(255,160,80,0.35); background: rgba(255,160,80,0.12); }
.pill-gray { color: rgba(255,255,255,0.75); border-color: rgba(255,255,255,0.15); background: rgba(255,255,255,0.04); }

.section-title { font-size: 16px; font-weight: 750; margin: 8px 0 10px 0; }
.muted { opacity: 0.75; font-size: 12px; }
</style>
        """,
        unsafe_allow_html=True,
    )

def risk_tier_from_median(median_pfs_days: float, cohort_median_pfs: float | None):
    if cohort_median_pfs is not None:
        return ("Lower-risk", "green") if median_pfs_days >= cohort_median_pfs else ("Higher-risk", "red")
    # fallback tiers
    if median_pfs_days < 365:
        return ("Higher-risk", "red")
    if median_pfs_days < 900:
        return ("Medium-risk", "orange")
    return ("Lower-risk", "green")

def build_badges(df: pd.DataFrame, row: pd.Series):
    """
    Produces badges for a small set of fields if present.
    Values are bucketed relative to cohort quantiles to avoid unit debates in the demo.
    """
    badges = []

    # TMB proxy
    if _exists(row, "tmb_proxy"):
        q = _cohort_quantiles(df, "tmb_proxy")
        lvl = _level_from_quantiles(float(row["tmb_proxy"]), q, high_label="High", low_label="Low")
        tone = "red" if lvl == "High" else ("blue" if lvl == "Low" else "gray")
        badges.append((_pill(f"TMB: {_fmt_num(row['tmb_proxy'],2)} ({lvl})", tone), "tmb_proxy"))

    # PD-L1 expression (CD274)
    if _exists(row, "CD274_expr"):
        q = _cohort_quantiles(df, "CD274_expr")
        lvl = _level_from_quantiles(float(row["CD274_expr"]), q, high_label="High", low_label="Low")
        tone = "green" if lvl == "High" else ("blue" if lvl == "Low" else "gray")
        badges.append((_pill(f"PD-L1: {_fmt_num(row['CD274_expr'],2)} ({lvl})", tone), "CD274_expr"))

    # Signatures if present
    for col, label, hot_tone, cold_tone in [
        ("sig_immune_ifn", "Immune", "green", "blue"),
        ("sig_prolif", "Proliferation", "orange", "blue"),
        ("sig_hypoxia", "Hypoxia", "red", "blue"),
        ("sig_emt", "EMT", "orange", "blue"),
    ]:
        if _exists(row, col):
            q = _cohort_quantiles(df, col)
            lvl = _level_from_quantiles(float(row[col]), q, high_label="High", low_label="Low")
            if label == "Immune":
                # translate High->Hot, Low->Cold for talk-track
                lvl2 = "Hot" if lvl == "High" else ("Cold" if lvl == "Low" else "Mid")
                tone = hot_tone if lvl2 == "Hot" else (cold_tone if lvl2 == "Cold" else "gray")
                badges.append((_pill(f"{label}: {lvl2}", tone), col))
            else:
                tone = hot_tone if lvl == "High" else (cold_tone if lvl == "Low" else "gray")
                badges.append((_pill(f"{label}: {lvl}", tone), col))

    # Key mutations flags if present
    mut_cols = [c for c in row.index if c.startswith("mut_")]
    key_mut = []
    for gene in ["EGFR", "ALK", "KRAS", "STK11", "TP53", "CDKN2A"]:
        c = f"mut_{gene}"
        if c in mut_cols and int(row.get(c, 0) or 0) == 1:
            key_mut.append(gene)
    if len(key_mut) > 0:
        badges.append((_pill(f"Key muts: {', '.join(key_mut[:3])}{'…' if len(key_mut)>3 else ''}", "orange"), "mut_key"))

    return badges

def build_risk_assessment(df: pd.DataFrame, row: pd.Series, pred: dict, cohort_median_pfs: float | None):
    """
    Generates 3–5 evidence-tied bullets. Keep wording defensible for VC/Pharma.
    """
    reasons = []
    tier, _ = risk_tier_from_median(pred["median_pfs"], cohort_median_pfs)

    # Curve shape: early drop or flat
    S = pred["S_pfs"]
    t = pred["t_pfs_days"]
    if len(S) >= 8:
        early = float(S[min(8, len(S)-1)])
        if early < 0.85:
            reasons.append("Curve drops early → elevated near-term progression risk signal.")
        elif early > 0.95:
            reasons.append("Curve stays near 1 early → low near-term progression risk signal.")

    # Imaging: tumor volume / diameter
    if _exists(row, "tumor_volume_ml"):
        q = _cohort_quantiles(df, "tumor_volume_ml")
        lvl = _level_from_quantiles(float(row["tumor_volume_ml"]), q, high_label="High", low_label="Low")
        if lvl == "High":
            reasons.append(f"High baseline tumor burden (tumor_volume_ml={_fmt_num(row['tumor_volume_ml'],1)}) can correlate with shorter PFS.")
        elif lvl == "Low":
            reasons.append(f"Low baseline tumor burden (tumor_volume_ml={_fmt_num(row['tumor_volume_ml'],1)}) supports longer PFS signal.")

    # TMB / PD-L1 / immune
    if _exists(row, "tmb_proxy"):
        q = _cohort_quantiles(df, "tmb_proxy")
        lvl = _level_from_quantiles(float(row["tmb_proxy"]), q, high_label="High", low_label="Low")
        if lvl == "High":
            reasons.append("TMB proxy is high → potentially more immunogenic tumor biology (context for IO response).")
        elif lvl == "Low":
            reasons.append("TMB proxy is low → less immunogenic signal (may correlate with lower IO benefit in some settings).")

    if _exists(row, "CD274_expr"):
        q = _cohort_quantiles(df, "CD274_expr")
        lvl = _level_from_quantiles(float(row["CD274_expr"]), q, high_label="High", low_label="Low")
        if lvl == "High":
            reasons.append("PD-L1 (CD274) expression is high → supports an 'immune-visible' phenotype signal.")
        elif lvl == "Low":
            reasons.append("PD-L1 (CD274) expression is low → immune-evasion / IO-resistance signal in some settings.")

    if _exists(row, "sig_immune_ifn"):
        q = _cohort_quantiles(df, "sig_immune_ifn")
        lvl = _level_from_quantiles(float(row["sig_immune_ifn"]), q, high_label="High", low_label="Low")
        if lvl == "High":
            reasons.append("Immune IFN signature is high ('hot') → supports better immune engagement signal.")
        elif lvl == "Low":
            reasons.append("Immune IFN signature is low ('cold') → supports weaker immune engagement signal.")

    # Prolif/hypoxia/EMT
    for col, name in [("sig_prolif","proliferation"), ("sig_hypoxia","hypoxia"), ("sig_emt","EMT/invasion")]:
        if _exists(row, col):
            q = _cohort_quantiles(df, col)
            lvl = _level_from_quantiles(float(row[col]), q, high_label="High", low_label="Low")
            if lvl == "High":
                reasons.append(f"High {name} signature → typically aligns with more aggressive progression dynamics.")
                break

    # Clinical stage if present
    for stage_col in ["ajcc_pathologic_stage", "ajcc_clinical_stage"]:
        if _exists(row, stage_col):
            reasons.append(f"Stage context: {stage_col}={row[stage_col]} (used as part of multimodal conditioning).")
            break

    # Treatment flags
    tx_bits = []
    for c, lab in [("tx_had_surgery","Surgery"), ("tx_had_radiation","Radiation"), ("tx_had_pharma","Systemic")]:
        if c in row.index and not pd.isna(row[c]) and int(row[c] or 0) == 1:
            tx_bits.append(lab)
    if len(tx_bits) > 0:
        reasons.append(f"Recorded treatment presence flags: {', '.join(tx_bits)} (TCGA treatment timing is sparse; we surface reliable presence evidence).")

    # Keep 3–5, bias to clarity
    if len(reasons) < 3:
        reasons.append("Multimodal fusion (imaging + RNA + mutations + clinical) conditions the survival curve; interpretation is relative risk, not a single deterministic 'event date'.")
    reasons = reasons[:5]

    return tier, reasons

def plot_survival(ax, t_days, S, pred_median, obs_time=None, obs_event=None, title="PFS", line_label=None):
    ax.plot(t_days, S, linewidth=2.0, label=line_label or f"Predicted {title} S(t)")
    ax.set_xlabel("Days")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.25)

    # Predicted median: S(t)=0.5 crossing
    ax.axvline(pred_median, linestyle="--", linewidth=1.5, label=f"Pred median {title}")

    # Observed marker line
    if obs_time is not None and not (isinstance(obs_time, float) and np.isnan(obs_time)):
        ax.axvline(obs_time, linestyle=":", linewidth=1.8, label=f"Observed {title} time")

        # Event/censor marker at curve height
        y = np.interp(obs_time, t_days, S)
        if obs_event is None or (isinstance(obs_event, float) and np.isnan(obs_event)):
            ax.scatter([obs_time], [y], s=60, marker="o", label="Observed marker")
        else:
            if int(obs_event) == 1:
                ax.scatter([obs_time], [y], s=70, marker="o", label="Observed event")
            else:
                ax.scatter([obs_time], [y], s=70, marker="^", label="Observed censored")

    ax.legend(loc="upper right")

def top_differences(df: pd.DataFrame, a: pd.Series, b: pd.Series, max_items=10):
    """
    Returns a compact delta table focusing on high-value demo fields.
    """
    keys = [
        ("tmb_proxy", "TMB proxy"),
        ("CD274_expr", "PD-L1 (CD274 expr)"),
        ("sig_immune_ifn", "Immune IFN signature"),
        ("sig_prolif", "Proliferation signature"),
        ("sig_hypoxia", "Hypoxia signature"),
        ("tumor_volume_ml", "Tumor volume (ml)"),
        ("tumor_longest_diam_mm", "Longest diameter (mm)"),
        ("ajcc_pathologic_stage", "Pathologic stage"),
        ("tx_had_pharma", "Tx: systemic present"),
        ("tx_had_radiation", "Tx: radiation present"),
        ("tx_had_surgery", "Tx: surgery present"),
    ]
    rows = []
    for col, label in keys:
        if col not in df.columns:
            continue
        va = a.get(col, np.nan)
        vb = b.get(col, np.nan)
        if isinstance(va, str) or isinstance(vb, str):
            if str(va) != str(vb) and str(va) != "nan" and str(vb) != "nan":
                rows.append({"Feature": label, "A": str(va), "B": str(vb), "Delta": "—"})
        else:
            va2 = pd.to_numeric(pd.Series([va]), errors="coerce").iloc[0]
            vb2 = pd.to_numeric(pd.Series([vb]), errors="coerce").iloc[0]
            if pd.isna(va2) and pd.isna(vb2):
                continue
            if (not pd.isna(va2)) and (not pd.isna(vb2)):
                rows.append({"Feature": label, "A": float(va2), "B": float(vb2), "Delta": float(vb2 - va2)})
            else:
                rows.append({"Feature": label, "A": _fmt_num(va2,2), "B": _fmt_num(vb2,2), "Delta": "—"})

    # Rank numeric deltas by magnitude; keep strings too
    def score(r):
        d = r["Delta"]
        return abs(d) if isinstance(d, (float, int, np.floating, np.integer)) else 0.0

    rows_sorted = sorted(rows, key=score, reverse=True)[:max_items]
    return pd.DataFrame(rows_sorted)

def patient_header_card(df: pd.DataFrame, row: pd.Series, pred: dict, cohort_median_pfs: float | None, cohort_median_os: float | None):
    tier, reasons = build_risk_assessment(df, row, pred, cohort_median_pfs)
    tone = "green" if "Lower" in tier else ("orange" if "Medium" in tier else "red")

    pid = str(row.get("patient_id", ""))
    split = str(row.get("split", "unknown"))

    # Demographics / stage fields (best-effort)
    age = row.get("age_at_dx_years", np.nan)
    sex = row.get("gender", row.get("sex", "—"))
    stage = row.get("ajcc_pathologic_stage", row.get("ajcc_clinical_stage", "—"))
    smoke = row.get("tobacco_smoking_status", "—")

    # Treatment at-a-glance
    tx = []
    for c, lab in [("tx_had_surgery","Surgery"), ("tx_had_radiation","Radiation"), ("tx_had_pharma","Systemic")]:
        if c in row.index and not pd.isna(row[c]) and int(row[c] or 0) == 1:
            tx.append(lab)
    tx_text = ", ".join(tx) if len(tx) else "Not listed"

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(f"### {pid}  ·  **{split.upper()}**  ·  {_pill(tier, tone)}", unsafe_allow_html=True)

    # KPIs row
    obs_pfs = row.get("pfi_days", np.nan)
    obs_os  = row.get("os_days", np.nan)
    st.markdown(
        f"""
<div class="kpi-row">
  <div class="kpi"><div class="k">Pred median PFS</div><div class="v">{_fmt_num(pred["median_pfs"],0)} d</div></div>
  <div class="kpi"><div class="k">Pred median OS</div><div class="v">{_fmt_num(pred["median_os"],0)} d</div></div>
  <div class="kpi"><div class="k">Observed PFS / OS</div><div class="v">{_fmt_num(obs_pfs,0)} / {_fmt_num(obs_os,0)} d</div></div>
  <div class="kpi"><div class="k">Cohort median PFS / OS</div><div class="v">{_fmt_num(cohort_median_pfs,0)} / {_fmt_num(cohort_median_os,0)} d</div></div>
</div>
        """,
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="subcard">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Patient card</div>', unsafe_allow_html=True)
        st.markdown(f"- **Age:** {_fmt_num(age,0)}")
        st.markdown(f"- **Sex:** {sex}")
        st.markdown(f"- **Stage:** {stage}")
        st.markdown(f"- **Smoking:** {smoke}")
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="subcard">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Treatments (at-a-glance)</div>', unsafe_allow_html=True)
        st.markdown(f"- **Treatments present:** {tx_text}")
        if _exists(row, "tx_types_any"):
            st.markdown(f"- **Tx types (raw):** {row['tx_types_any']}")
        if _exists(row, "tx_intent_any"):
            st.markdown(f"- **Tx intent (raw):** {row['tx_intent_any']}")
        st.markdown("</div>", unsafe_allow_html=True)

    # Evidence expander
    with st.expander("Quick evidence (why the curve looks like this)", expanded=False):
        for r in reasons:
            st.markdown(f"- {r}")

    st.markdown("</div>", unsafe_allow_html=True)

def molecular_panel(df: pd.DataFrame, row: pd.Series):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Molecular & Expression (badges)</div>', unsafe_allow_html=True)

    badges = build_badges(df, row)
    if len(badges) == 0:
        st.markdown('<span class="muted">No molecular/signature fields found in this feature table.</span>', unsafe_allow_html=True)
    else:
        html = "".join([b[0] for b in badges])
        st.markdown(html, unsafe_allow_html=True)

    st.markdown('<div class="muted">Badges are bucketed relative to the cohort distribution (quantiles) to keep the demo defensible across units.</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

def curve_panel(df: pd.DataFrame, row: pd.Series, pred: dict):
    pfi_days = row.get("pfi_days", np.nan)
    os_days  = row.get("os_days", np.nan)
    pfi_event = row.get("pfi_event", np.nan) if "pfi_event" in row.index else np.nan
    os_event  = row.get("os_event", np.nan)  if "os_event" in row.index else np.nan

    tab1, tab2 = st.tabs(["PFS", "OS"])
    with tab1:
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        plot_survival(
            ax,
            pred["t_pfs_days"], pred["S_pfs"], pred["median_pfs"],
            obs_time=pfi_days, obs_event=pfi_event,
            title="PFS",
            line_label=f"{row['patient_id']} (pred median={_fmt_num(pred['median_pfs'],0)}d)"
        )
        st.pyplot(fig, use_container_width=True)
        st.caption("Dashed line = predicted median (S(t)=0.5). Dotted line = observed time from CDR tables. Circle=event, triangle=censored (if event flags exist).")

        st.markdown(
            f"**Also show ‘predicted mean PFS’ (area under S(t))**: `{_fmt_num(pred['mean_pfs'],0)} days` "
            f"(useful when stakeholders ask 'why not predict one time?')."
        )

    with tab2:
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        plot_survival(
            ax,
            pred["t_os_days"], pred["S_os"], pred["median_os"],
            obs_time=os_days, obs_event=os_event,
            title="OS",
            line_label=f"{row['patient_id']} (pred median={_fmt_num(pred['median_os'],0)}d)"
        )
        st.pyplot(fig, use_container_width=True)
        st.caption("Same legend semantics as PFS.")
        st.markdown(f"**Predicted mean OS (area under S(t))**: `{_fmt_num(pred['mean_os'],0)} days`")

def details_tabs(df: pd.DataFrame, rows: list[pd.Series]):
    tabs = st.tabs(["Imaging", "RNA + signatures", "Mutations + TMB", "Clinical/Biospecimen", "Raw profile"])
    # Imaging
    with tabs[0]:
        cols = [c for c in df.columns if c.startswith("tumor_") or c.startswith("rad_")]
        keep = ["patient_id","split"] + cols
        show = pd.DataFrame([r.reindex(keep).to_dict() for r in rows])
        st.dataframe(show, use_container_width=True, hide_index=True)
    # RNA + signatures
    with tabs[1]:
        gene_cols = [c for c in df.columns if c.endswith("_expr")]
        sig_cols  = [c for c in df.columns if c.startswith("sig_")]
        keep = ["patient_id","split"] + sig_cols + [c for c in ["EGFR_expr","KRAS_expr","STK11_expr","TP53_expr","CD274_expr","MKI67_expr","VEGFA_expr","IFNG_expr"] if c in df.columns]
        show = pd.DataFrame([r.reindex(keep).to_dict() for r in rows])
        st.dataframe(show, use_container_width=True, hide_index=True)
    # MAF
    with tabs[2]:
        mut_cols = [c for c in df.columns if c.startswith("mut_")]
        keep = ["patient_id","split"] + [c for c in ["tmb_proxy","maf_mut_count_nonsyn"] if c in df.columns] + mut_cols
        show = pd.DataFrame([r.reindex(keep).to_dict() for r in rows])
        st.dataframe(show, use_container_width=True, hide_index=True)
    # Clinical/Biospecimen + treatment flags
    with tabs[3]:
        clin_cols = [c for c in df.columns if c.startswith("ajcc_") or c in {"gender","race","ethnicity","age_at_dx_years","tobacco_smoking_status","tumor_grade","histology"}]
        tx_cols   = [c for c in df.columns if c.startswith("tx_")]
        bio_cols  = [c for c in df.columns if c.startswith("bio_")]
        keep = ["patient_id","split"] + clin_cols + tx_cols + bio_cols
        show = pd.DataFrame([r.reindex(keep).to_dict() for r in rows])
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.caption("TCGA treatment timing is sparse; presence flags are the most reliable demo-friendly fields.")
    # Raw
    with tabs[4]:
        for r in rows:
            st.write(r.to_frame("value"))

def patient_panel(df: pd.DataFrame, row: pd.Series, pred: dict, cohort_median_pfs: float | None, cohort_median_os: float | None, small=False):
    # Header card
    patient_header_card(df, row, pred, cohort_median_pfs, cohort_median_os)
    # Molecular badges
    molecular_panel(df, row)
    # Small curve + risk box
    if small:
        fig, ax = plt.subplots(figsize=(6.2, 3.2))
        pfi_days = row.get("pfi_days", np.nan)
        pfi_event = row.get("pfi_event", np.nan) if "pfi_event" in row.index else np.nan
        plot_survival(ax, pred["t_pfs_days"], pred["S_pfs"], pred["median_pfs"], obs_time=pfi_days, obs_event=pfi_event, title="PFS")
        st.pyplot(fig, use_container_width=True)

def main():
    st.set_page_config(page_title="Mevreon NSCLC Stage-2 Demo", layout="wide")
    inject_css()

    st.title("Mevreon NSCLC Stage-2 Demo — Multimodal Fusion → PFS/OS Forecast")
    st.caption("Prototype on TCGA-LUAD style inputs. UI surfaces fusion evidence (imaging + RNA + MAF + clinical/biospecimen) alongside forecast curves.")

    df = load_data()

    # Cohort medians (observed)
    cohort_median_pfs = float(pd.to_numeric(df.get("pfi_days", pd.Series([])), errors="coerce").dropna().median()) if "pfi_days" in df.columns else None
    cohort_median_os  = float(pd.to_numeric(df.get("os_days",  pd.Series([])), errors="coerce").dropna().median())  if "os_days" in df.columns  else None

    # Sidebar
    st.sidebar.header("Patient selection")
    mode = st.sidebar.radio("Mode", ["Single patient", "Compare patients"], index=0)

    all_ids = df["patient_id"].tolist()
    search = st.sidebar.text_input("Search patient_id (contains)", value="")
    if search.strip():
        all_ids = [p for p in all_ids if search.strip().lower() in p.lower()]
    if len(all_ids) == 0:
        st.sidebar.warning("No patient_ids match the search.")
        st.stop()

    if mode == "Single patient":
        pid = st.sidebar.selectbox("Select patient", all_ids, index=0)
        row = df[df["patient_id"] == pid].iloc[0]
        pred = predict_curves(row)

        # Main single-patient layout
        left, right = st.columns([1.15, 1])
        with left:
            patient_header_card(df, row, pred, cohort_median_pfs, cohort_median_os)
            molecular_panel(df, row)
        with right:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Forecast curves (with observed markers)</div>', unsafe_allow_html=True)
            curve_panel(df, row, pred)
            st.markdown("</div>", unsafe_allow_html=True)

        st.divider()
        st.markdown("### Detailed evidence (tabs)")
        details_tabs(df, [row])

    else:
        pids = st.sidebar.multiselect(
            f"Select up to {DEFAULT_MAX_COMPARE} patients",
            all_ids,
            default=all_ids[: min(2, len(all_ids))]
        )
        if len(pids) == 0:
            st.stop()
        if len(pids) > DEFAULT_MAX_COMPARE:
            st.sidebar.warning(f"Showing first {DEFAULT_MAX_COMPARE}.")
            pids = pids[:DEFAULT_MAX_COMPARE]

        rows = [df[df["patient_id"] == p].iloc[0] for p in pids]
        preds = [predict_curves(r) for r in rows]

        st.markdown("### Compare patients (side-by-side panels)")
        # Grid 2 columns
        for i in range(0, len(rows), 2):
            cols = st.columns(2)
            for j in range(2):
                idx = i + j
                if idx >= len(rows):
                    continue
                with cols[j]:
                    patient_panel(df, rows[idx], preds[idx], cohort_median_pfs, cohort_median_os, small=True)

        # Differences row (first two)
        if len(rows) >= 2:
            st.divider()
            st.markdown("### Differences (top deltas) — first two selected patients")
            a, b = rows[0], rows[1]
            delta = top_differences(df, a, b, max_items=10)
            st.dataframe(delta, use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("### Detailed evidence (tabs)")
        details_tabs(df, rows)

    st.info("Demo note: With TCGA, treatment timing and longitudinal imaging are sparse. This UI therefore emphasizes reliable presence flags + multimodal evidence and shows survival as a probability curve (not a single deterministic date).")

if __name__ == "__main__":
    main()

