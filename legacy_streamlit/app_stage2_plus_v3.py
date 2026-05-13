#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mevreon NSCLC Stage-2 Demo UI (Streamlit)

Goal:
- Keep your *existing* Stage-2 training artifacts unchanged.
- Provide a more intuitive, VC/Pharma-friendly UX:
  * Patient “card header” (demographics + treatment at-a-glance)
  * Molecular & Expression badges (High/Low/Hot/Cold relative to cohort)
  * Risk Assessment box with 3–5 evidence-tied reasons
  * Compare view: 2-column patient panels + Differences row (top deltas)

Default artifacts (same as your working Stage-2 app):
- data_out/luad_features_with_imaging.csv
- models/fno_survival_stage2_pfs_os.pt
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

import streamlit as st
import matplotlib.pyplot as plt

# neural operator (already in your env)
from neuralop.models import FNO


# -----------------------------
# Paths / constants (DO NOT change training artifacts)
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "data_out" / "luad_features_with_imaging.csv"
DEFAULT_CKPT_PATH = BASE_DIR / "models" / "fno_survival_stage2_pfs_os.pt"

# Match training horizon / discretization used in your Stage-2 training script
DEFAULT_T_MAX_PFS = 2000.0
DEFAULT_T_MAX_OS = 2000.0


# -----------------------------
# Utilities
# -----------------------------
def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _safe_torch_load(path: Path):
    """
    PyTorch 2.6 changed default weights_only=True in torch.load.
    For *your own* checkpoints (trusted), we load with weights_only=False.
    """
    try:
        return torch.load(path, map_location=_device(), weights_only=False)
    except TypeError:
        # older torch doesn't have weights_only arg
        return torch.load(path, map_location=_device())


def _num(x, default=np.nan) -> float:
    try:
        v = float(x)
        if np.isnan(v) or np.isinf(v):
            return default
        return v
    except Exception:
        return default


def _fmt(x, nd=0, null="—") -> str:
    v = _num(x, default=np.nan)
    if np.isnan(v):
        return null
    if nd == 0:
        return f"{v:.0f}"
    return f"{v:.{nd}f}"


def _as_bool01(x) -> int:
    try:
        if pd.isna(x):
            return 0
        return 1 if int(float(x)) == 1 else 0
    except Exception:
        return 0


def _cohort_quantiles(df: pd.DataFrame, col: str) -> Optional[Dict[str, float]]:
    if col not in df.columns:
        return None
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(s) < 5:
        return None
    return {"p25": float(s.quantile(0.25)), "p50": float(s.quantile(0.50)), "p75": float(s.quantile(0.75))}


def _bucket(val: float, q: Optional[Dict[str, float]], high="High", low="Low") -> Optional[str]:
    if q is None or np.isnan(val):
        return None
    if val >= q["p75"]:
        return high
    if val <= q["p25"]:
        return low
    return "Mid"


def _interp_at(t: np.ndarray, y: np.ndarray, t0: float) -> float:
    if t is None or y is None:
        return float("nan")
    if np.isnan(t0):
        return float("nan")
    return float(np.interp(t0, t, y))


# -----------------------------
# Styling (lightweight, safe)
# -----------------------------
def inject_css():
    st.markdown(
        """
<style>
/* Theme-aware cards (works in Streamlit light or dark) */
:root{
  /* Default to DARK so Streamlit dark theme looks correct even if prefers-color-scheme isn't propagated */
  --card-bg: rgba(20,20,24,0.72);
  --subcard-bg: rgba(20,20,24,0.55);
  --pill-bg: rgba(30,30,36,0.86);
  --border: rgba(255,255,255,0.14);
  --muted: rgba(255,255,255,0.72);
}
@media (prefers-color-scheme: light){
  :root{
    --card-bg: rgba(255,255,255,0.78);
    --subcard-bg: rgba(255,255,255,0.66);
    --pill-bg: rgba(255,255,255,0.90);
    --border: rgba(0,0,0,0.10);
    --muted: rgba(0,0,0,0.70);
  }
  hr { border-top: 1px solid rgba(0,0,0,0.08); }
}

.block-container { padding-top: 1.4rem; padding-bottom: 2rem; }

.card{
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 14px 14px 10px 14px;
  margin-bottom: 12px;
}
.subcard{
  background: var(--subcard-bg);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 12px;
  margin-bottom: 12px;
}
.pills { display:flex; flex-wrap:wrap; gap: 6px; }
.pill{
  display:inline-block;
  padding: 4px 10px;
  border-radius: 999px;
  border: 1px solid var(--border);
  font-size: 12px;
  line-height: 1.2;
  margin-right: 6px;
  margin-bottom: 6px;
  background: var(--pill-bg);
}
.pill-red    { color: #b93b3b; border-color: rgba(220,90,90,0.45); background: rgba(220,90,90,0.14); }
.pill-green  { color: #2f8a55; border-color: rgba(60,190,120,0.45); background: rgba(60,190,120,0.14); }
.pill-blue   { color: #2f63b9; border-color: rgba(90,140,220,0.45); background: rgba(90,140,220,0.14); }
.pill-orange { color: #b36a00; border-color: rgba(220,150,70,0.50); background: rgba(220,150,70,0.16); }
.pill-gray   { color: var(--muted); border-color: rgba(127,127,127,0.22); background: rgba(127,127,127,0.10); }

.muted { opacity: 0.75; font-size: 12px; color: var(--muted); }
.section-title { font-size: 16px; font-weight: 850; margin: 6px 0 10px 0; }
.small-title { font-size: 14px; font-weight: 850; margin: 2px 0 8px 0; }
hr { border-top: 1px solid rgba(0,0,0,0.08); }


/* Reduce unwanted white blocks from dataframes/tables in dark theme */
[data-testid="stDataFrame"], [data-testid="stTable"] { background: transparent !important; }
[data-testid="stDataFrame"] * { background: transparent !important; }

</style>
        """,
        unsafe_allow_html=True,
    )


def pill(text: str, tone: str = "gray") -> str:
    return f'<span class="pill pill-{tone}">{text}</span>'


# -----------------------------
# Model definition (must match training script)
# -----------------------------
class Stage2SurvivalModel(nn.Module):
    """
    Minimal wrapper used in Stage-2 training:
    - a feature MLP ("fusion") to produce a context vector
    - an FNO that maps (time + context) -> hazard sequence
    - two heads for PFS and OS (separate hazards)
    """

    def __init__(
        self,
        n_features: int,
        t_steps: int,
        context_dim: int = 32,
        hidden_dim: int = 128,
        fno_hidden: int = 64,
        n_modes: Tuple[int, ...] = (16,),
    ):
        super().__init__()
        self.t_steps = int(t_steps)
        self.context_dim = int(context_dim)

        self.fusion = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, context_dim),
        )

        # in_channels = time (1) + context_dim
        self.fno = FNO(
            n_modes=n_modes,
            hidden_channels=fno_hidden,
            in_channels=1 + context_dim,
            out_channels=2,   # 2 hazards: [PFS, OS]
        )

    def forward(self, x_feat: torch.Tensor, t_grid: torch.Tensor) -> torch.Tensor:
        """
        x_feat: [B, F]
        t_grid: [B, T, 1]  normalized [0..1]
        return hazards logits: [B, T, 2]
        """
        z = self.fusion(x_feat)                 # [B, C]
        z_rep = z[:, None, :].repeat(1, t_grid.shape[1], 1)     # [B, T, C]
        fno_in = torch.cat([t_grid, z_rep], dim=-1)             # [B, T, 1+C]
        fno_in = fno_in.permute(0, 2, 1).contiguous()           # [B, 1+C, T]
        out = self.fno(fno_in)                                  # [B, 2, T]
        out = out.permute(0, 2, 1).contiguous()                 # [B, T, 2]
        return out


# -----------------------------
# Load data + checkpoint
# -----------------------------
@dataclass
class Artifacts:
    df: pd.DataFrame
    model: Stage2SurvivalModel
    feature_cols: List[str]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    t_steps: int
    tmax_pfs: float
    tmax_os: float


@st.cache_resource(show_spinner=False)
def load_artifacts(data_path: Path = DEFAULT_DATA_PATH, ckpt_path: Path = DEFAULT_CKPT_PATH) -> Artifacts:
    if not data_path.exists():
        raise FileNotFoundError(f"Missing CSV: {data_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    df = pd.read_csv(data_path)
    if "patient_id" not in df.columns:
        raise KeyError("CSV must contain patient_id column.")
    df["patient_id"] = df["patient_id"].astype(str)

    ckpt = _safe_torch_load(ckpt_path)
    if not isinstance(ckpt, dict):
        raise TypeError(f"Unexpected checkpoint type: {type(ckpt)}")

    feature_cols = ckpt.get("feature_cols")
    if not feature_cols:
        raise KeyError("Checkpoint missing 'feature_cols'.")

    scaler_mean = np.array(ckpt.get("scaler_mean", np.zeros(len(feature_cols))), dtype=np.float32)
    scaler_scale = np.array(ckpt.get("scaler_scale", np.ones(len(feature_cols))), dtype=np.float32)

    # training-time defaults (fall back safely)
    t_steps = int(ckpt.get("t_steps", 64))
    tmax_pfs = float(ckpt.get("tmax_pfs", DEFAULT_T_MAX_PFS))
    tmax_os = float(ckpt.get("tmax_os", DEFAULT_T_MAX_OS))
    context_dim = int(ckpt.get("context_dim", 32))
    hidden_dim = int(ckpt.get("hidden_dim", 128))
    fno_hidden = int(ckpt.get("fno_hidden", 64))

    model = Stage2SurvivalModel(
        n_features=len(feature_cols),
        t_steps=t_steps,
        context_dim=context_dim,
        hidden_dim=hidden_dim,
        fno_hidden=fno_hidden,
        n_modes=(16,),
    ).to(_device())
    model.eval()

    sd = ckpt.get("state_dict")
    if sd is None:
        # legacy layout: try common keys
        if "model_state_dict" in ckpt:
            sd = ckpt["model_state_dict"]
        else:
            raise KeyError("Checkpoint missing 'state_dict' (or 'model_state_dict').")

    # IMPORTANT: strict=False avoids surprises when ckpt contains extra keys (e.g., _metadata)
    model.load_state_dict(sd, strict=False)

    return Artifacts(
        df=df,
        model=model,
        feature_cols=list(feature_cols),
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
        t_steps=t_steps,
        tmax_pfs=tmax_pfs,
        tmax_os=tmax_os,
    )


# -----------------------------
# Prediction + plotting
# -----------------------------
def predict_patient(row: pd.Series, art: Artifacts) -> Dict[str, np.ndarray | float]:
    """Run inference for one patient and return smooth survival curves.

    Important: the model is trained on *discrete time steps* but the UI is in *days*.
    We therefore (a) optionally run the model at a higher temporal resolution for plotting,
    and (b) scale the cumulative hazard by the day-step (dt_days) so medians are in days.

    This keeps the demo aligned with clinical metrics (PFS/OS in days) and avoids
    visually "flat" curves caused by under-scaling of cumulative hazard.
    """

    feat = row.reindex(art.feature_cols).to_numpy(dtype=np.float32)
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)

    x = (feat - art.scaler_mean) / (art.scaler_scale + 1e-8)
    xb = torch.tensor(x[None, :], dtype=torch.float32, device=_device())  # [1, F]

    # Higher curve resolution for a smoother plot (does NOT change training artifacts).
    # FNO generally supports variable temporal resolution at inference; if not, we fall back.
    plot_steps = int(max(art.t_steps, 256))

    def _run(steps: int):
        t_grid = torch.linspace(0.0, 1.0, steps, device=_device())[None, :, None]  # [1, T, 1]
        with torch.no_grad():
            logits = art.model(xb, t_grid)           # [1, T, 2]
            hazards = torch.sigmoid(logits)          # [1, T, 2] in (0,1)
        h_pfs = hazards[0, :, 0].detach().cpu().numpy()
        h_os  = hazards[0, :, 1].detach().cpu().numpy()
        return h_pfs, h_os

    try:
        h_pfs, h_os = _run(plot_steps)
    except Exception:
        plot_steps = int(art.t_steps)
        h_pfs, h_os = _run(plot_steps)

    # Map discrete steps onto day-axis.
    t_days_pfs = np.linspace(0.0, float(art.tmax_pfs), plot_steps)
    t_days_os  = np.linspace(0.0, float(art.tmax_os),  plot_steps)

    dt_pfs_days = float(t_days_pfs[1] - t_days_pfs[0]) if plot_steps > 1 else 1.0
    dt_os_days  = float(t_days_os[1]  - t_days_os[0])  if plot_steps > 1 else 1.0

    # Convert hazards to survival via cumulative hazard (continuous-time approximation).
    H_pfs = np.cumsum(h_pfs * dt_pfs_days)
    H_os  = np.cumsum(h_os  * dt_os_days)
    S_pfs = np.exp(-H_pfs)
    S_os  = np.exp(-H_os)

    # Smooth to a dense daily grid for plotting/median extraction.
    def _densify(t_days: np.ndarray, S: np.ndarray, tmax: float) -> tuple[np.ndarray, np.ndarray]:
        # Cap density for very large horizons; keep at least ~2000 points.
        if tmax <= 6000:
            t_dense = np.linspace(0.0, tmax, int(tmax) + 1)  # daily
        else:
            t_dense = np.linspace(0.0, tmax, 2001)
        S_dense = np.interp(t_dense, t_days, S)
        return t_dense, S_dense

    t_pfs_dense, S_pfs_dense = _densify(t_days_pfs, S_pfs, float(art.tmax_pfs))
    t_os_dense,  S_os_dense  = _densify(t_days_os,  S_os,  float(art.tmax_os))

    def median_time(t_days: np.ndarray, S: np.ndarray) -> float:
        # Median survival time = smallest t s.t. S(t) <= 0.5 (with linear interpolation).
        if len(t_days) == 0:
            return float('nan')
        if S[0] <= 0.5:
            return float(t_days[0])
        below = np.where(S <= 0.5)[0]
        if len(below) == 0:
            return float(t_days[-1])
        i = int(below[0])
        if i == 0:
            return float(t_days[0])
        t0, t1 = float(t_days[i-1]), float(t_days[i])
        s0, s1 = float(S[i-1]), float(S[i])
        if s1 == s0:
            return t1
        # S is decreasing; s1 < s0. Interpolate to S=0.5.
        frac = (0.5 - s0) / (s1 - s0)
        return float(t0 + frac * (t1 - t0))

    med_pfs = median_time(t_pfs_dense, S_pfs_dense)
    med_os  = median_time(t_os_dense,  S_os_dense)

    mean_pfs = float(np.trapz(S_pfs_dense, t_pfs_dense))
    mean_os  = float(np.trapz(S_os_dense,  t_os_dense))

    return {
        # Dense curves used for UI/plots
        "t_pfs": t_pfs_dense, "S_pfs": S_pfs_dense, "median_pfs": med_pfs, "mean_pfs": mean_pfs,
        "t_os":  t_os_dense,  "S_os":  S_os_dense,  "median_os":  med_os,  "mean_os":  mean_os,
        # Raw hazards retained for debugging (optional)
        "h_pfs": h_pfs, "h_os": h_os,
    }


def plot_survival_curve_single(
    t: np.ndarray,
    S: np.ndarray,
    title: str,
    median_pred: float,
    obs_time: Optional[float] = None,
    obs_event: Optional[int] = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(t, S, label="Predicted survival S(t)")

    # Pred median
    ax.axvline(median_pred, linestyle="--", linewidth=1.5, label="Predicted median (S=0.5)")

    # Observed marker line
    if obs_time is not None and not np.isnan(obs_time):
        ax.axvline(obs_time, linestyle=":", linewidth=1.5, label="Observed time (dataset)")
        # event marker at the curve height
        y = float(np.interp(obs_time, t, S))
        if obs_event is not None:
            if int(obs_event) == 1:
                ax.plot([obs_time], [y], marker="o", markersize=7, label="Observed event")
            else:
                ax.plot([obs_time], [y], marker="^", markersize=7, label="Observed censored")

    ax.set_title(title)
    ax.set_xlabel("Days")
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    return fig


# -----------------------------
# UX: badges, patient header, risk assessment, deltas
# -----------------------------
def patient_header_fields(row: pd.Series) -> Dict[str, str]:
    # best-effort, based on your CSV columns
    age = row.get("age_at_diagnosis_years", row.get("age_at_dx_years", row.get("age_at_diagnosis", np.nan)))
    sex = row.get("gender", row.get("sex", "—"))
    stage = row.get("ajcc_pathologic_stage", row.get("ajcc_clinical_stage", row.get("tumor_stage", "—")))
    smoke = row.get("tobacco_smoking_status", "—")
    return {
        "Age": _fmt(age, 0),
        "Sex": str(sex) if (sex is not None and str(sex).strip() != "") else "—",
        "Stage": str(stage) if (stage is not None and str(stage).strip() != "") else "—",
        "Smoking": str(smoke) if (smoke is not None and str(smoke).strip() != "") else "—",
    }


def treatment_at_a_glance(row: pd.Series) -> List[str]:
    items = []
    # from your treatment features
    if "tx_had_surgery" in row.index and _as_bool01(row["tx_had_surgery"]) == 1:
        items.append("Surgery")
    if "tx_had_radiation" in row.index and _as_bool01(row["tx_had_radiation"]) == 1:
        items.append("Radiation")
    if "tx_had_pharma" in row.index and _as_bool01(row["tx_had_pharma"]) == 1:
        items.append("Systemic therapy (presence flag)")
    return items


def build_badges(df: pd.DataFrame, row: pd.Series) -> List[str]:
    badges: List[str] = []

    # --- Mutation flags ---
    mut_cols = [c for c in df.columns if c.startswith("mut_")]
    mut_hits = [c.replace("mut_", "") for c in mut_cols if _as_bool01(row.get(c, 0)) == 1]
    for g in mut_hits[:8]:
        badges.append(pill(f"{g} mutation", "red"))

    # --- TMB proxy ---
    for c in ["tmb_proxy", "tmb", "tmb_high"]:
        if c in df.columns:
            v = _num(row.get(c, np.nan))
            if not np.isnan(v):
                q = _cohort_quantiles(df, c)
                lvl = _bucket(v, q)
                if lvl:
                    tone = "orange" if lvl == "High" else ("blue" if lvl == "Low" else "gray")
                    badges.append(pill(f"TMB: {lvl}", tone))
                break

    # --- Key signatures / expression ---
    key_scores = [
        ("immune_score", "Immune"),
        ("prolif_score", "Proliferation"),
        ("emt_score", "EMT/Invasion"),
        ("angio_score", "Angiogenesis"),
        ("CD274_expr", "PD-L1 (CD274)"),
        ("IFNG_expr", "IFNG"),
        ("MKI67_expr", "MKI67"),
        ("VEGFA_expr", "VEGFA"),
    ]
    for col, label in key_scores:
        if col not in df.columns:
            continue
        v = _num(row.get(col, np.nan))
        if np.isnan(v):
            continue
        q = _cohort_quantiles(df, col)
        lvl = _bucket(v, q)
        if not lvl:
            continue

        # Tone mapping (signals, not medical claims)
        if col in ["immune_score", "IFNG_expr", "CD274_expr"]:
            tone = "green" if lvl == "High" else ("blue" if lvl == "Low" else "gray")
        elif col in ["prolif_score", "MKI67_expr", "emt_score", "VEGFA_expr", "angio_score"]:
            tone = "red" if lvl == "High" else ("blue" if lvl == "Low" else "gray")
        else:
            tone = "gray"
        badges.append(pill(f"{label}: {lvl}", tone))

    # --- Imaging burden (if present) ---
    for col, label in [
        ("tumor_volume_ml", "Tumor burden"),
        ("tumor_longest_diam_mm", "Tumor diameter"),
        ("n_lesions", "Lesion count"),
    ]:
        if col in df.columns:
            v = _num(row.get(col, np.nan))
            if not np.isnan(v):
                q = _cohort_quantiles(df, col)
                lvl = _bucket(v, q)
                if lvl:
                    tone = "red" if lvl == "High" else ("blue" if lvl == "Low" else "gray")
                    badges.append(pill(f"{label}: {lvl}", tone))

    # keep compact
    return badges[:14]


def risk_assessment(
    df: pd.DataFrame,
    row: pd.Series,
    pred: Dict[str, np.ndarray | float],
    cohort_median_pfs: Optional[float],
    cohort_median_os: Optional[float],
    risk_rule: str = "cohort_median",
) -> Tuple[str, str, List[str]]:
    """
    Returns: (band_label, band_tone, bullets)
    """
    med_pfs = float(pred["median_pfs"])
    med_os = float(pred["median_os"])
    # Risk band (two options):
    #  - cohort_median: compare predicted median PFS to cohort median PFS (relative ranking)
    #  - pfs_12m: use predicted 12-month PFS probability (clinically interpretable, cohort-invariant)
    rule = (risk_rule or "cohort_median").strip().lower()

    if rule == "pfs_12m":
        # interpolate S(t) at 365 days
        t = np.asarray(pred["t_pfs"], dtype=float)
        S = np.asarray(pred["S_pfs"], dtype=float)
        if len(t) >= 2:
            S_12m = float(np.interp(365.0, t, S))
        else:
            S_12m = float(S[0]) if len(S) else float("nan")

        if not np.isnan(S_12m):
            if S_12m < 0.50:
                band = (f"Higher-risk (12m PFS {S_12m:.0%})", "red")
            elif S_12m < 0.70:
                band = (f"Moderate-risk (12m PFS {S_12m:.0%})", "orange")
            else:
                band = (f"Lower-risk (12m PFS {S_12m:.0%})", "green")
        else:
            band = ("Risk band (prototype)", "orange")

    else:
        # Default: relative to cohort median
        if cohort_median_pfs is not None and not np.isnan(cohort_median_pfs):
            if med_pfs >= float(cohort_median_pfs):
                band = (f"Lower-risk vs cohort (≥ median {cohort_median_pfs:.0f}d)", "green")
            else:
                band = (f"Higher-risk vs cohort (< median {cohort_median_pfs:.0f}d)", "red")
        else:
            band = ("Risk band (prototype)", "orange")

    bullets: List[str] = []
    bullets.append(f"Predicted distribution: median PFS = {med_pfs:.0f} d; median OS = {med_os:.0f} d (from full curve, not a single point).")

    # Burden
    if "tumor_volume_ml" in df.columns:
        v = _num(row.get("tumor_volume_ml", np.nan))
        lvl = _bucket(v, _cohort_quantiles(df, "tumor_volume_ml"))
        if lvl == "High":
            bullets.append("High baseline tumor burden (imaging) is a consistent progression driver in the model conditioning.")
        elif lvl == "Low":
            bullets.append("Low baseline tumor burden (imaging) supports longer time-to-progression in conditioning signals.")

    # Stage
    stage = str(row.get("ajcc_pathologic_stage", row.get("tumor_stage", ""))).upper()
    if any(s in stage for s in ["III", "IV"]):
        bullets.append("Advanced stage field is present → generally aligns with higher progression risk in cohort-level patterns.")
    elif any(s in stage for s in ["I", "II"]):
        bullets.append("Earlier stage field is present → aligns with comparatively lower progression risk in cohort-level patterns.")

    # Immune / PD-L1 / TMB
    if "immune_score" in df.columns:
        v = _num(row.get("immune_score", np.nan))
        lvl = _bucket(v, _cohort_quantiles(df, "immune_score"))
        if lvl == "High":
            bullets.append("Immune signature is high (relative) → immune-visible phenotype signal.")
        elif lvl == "Low":
            bullets.append("Immune signature is low (relative) → immune-cold signal, often associated with weaker IO response.")
    if "tmb_proxy" in df.columns:
        v = _num(row.get("tmb_proxy", np.nan))
        lvl = _bucket(v, _cohort_quantiles(df, "tmb_proxy"))
        if lvl == "High":
            bullets.append("TMB proxy is high (relative) → can correlate with neoantigen load signals in some cohorts.")
    if "CD274_expr" in df.columns:
        v = _num(row.get("CD274_expr", np.nan))
        lvl = _bucket(v, _cohort_quantiles(df, "CD274_expr"))
        if lvl == "High":
            bullets.append("PD-L1 (CD274) expression is high (relative) → supports an immune-visible phenotype signal.")

    # Mutations (signals)
    for g, txt in [
        ("STK11", "STK11 mutation present → often associated with immune-cold phenotypes in LUAD."),
        ("KRAS", "KRAS mutation present → subtype signal; interacts with immune context in outcomes."),
        ("EGFR", "EGFR mutation present → driver signal; outcomes are therapy-dependent (flag as context)."),
        ("TP53", "TP53 mutation present → genomic instability signal."),
    ]:
        col = f"mut_{g}"
        if col in df.columns and _as_bool01(row.get(col, 0)) == 1:
            bullets.append(txt)

    # Keep to 5 bullets max (demo-friendly)
    bullets = bullets[:5]
    return band[0], band[1], bullets


def top_differences(
    df: pd.DataFrame,
    a: pd.Series,
    b: pd.Series,
    max_items: int = 10
) -> pd.DataFrame:
    """
    Show top 6–10 deltas across key interpretable fields.
    """
    key_cols = []
    # priority list (common for demo)
    for c in [
        "tumor_volume_ml", "tumor_longest_diam_mm", "n_lesions",
        "tmb_proxy", "immune_score", "prolif_score", "emt_score", "angio_score",
        "CD274_expr", "IFNG_expr", "MKI67_expr",
        "tx_had_surgery", "tx_had_radiation", "tx_had_pharma",
        "pfi_days", "os_days",
    ]:
        if c in df.columns:
            key_cols.append(c)

    # add a few mutation flags if present
    mut_cols = [c for c in df.columns if c.startswith("mut_")]
    key_cols.extend(mut_cols[:6])

    rows = []
    for col in key_cols:
        va = a.get(col, np.nan)
        vb = b.get(col, np.nan)

        # keep numeric deltas where possible
        va2 = pd.to_numeric(pd.Series([va]), errors="coerce").iloc[0]
        vb2 = pd.to_numeric(pd.Series([vb]), errors="coerce").iloc[0]
        if pd.isna(va2) and pd.isna(vb2):
            continue

        if (not pd.isna(va2)) and (not pd.isna(vb2)):
            rows.append({"Feature": col, "A": float(va2), "B": float(vb2), "Delta (B-A)": float(vb2 - va2)})
        else:
            rows.append({"Feature": col, "A": _fmt(va2, 2), "B": _fmt(vb2, 2), "Delta (B-A)": "—"})

    def score(r):
        d = r["Delta (B-A)"]
        return abs(d) if isinstance(d, (float, int, np.floating, np.integer)) else 0.0

    rows = sorted(rows, key=score, reverse=True)[:max_items]
    return pd.DataFrame(rows)


# -----------------------------
# Panel renderer
# -----------------------------
def render_patient_panel(
    df: pd.DataFrame,
    row: pd.Series,
    art: Artifacts,
    cohort_median_pfs: Optional[float],
    cohort_median_os: Optional[float],
    risk_rule: str = "cohort_median",
    compact: bool = False,
):
    pid = str(row["patient_id"])

    pred = predict_patient(row, art)

    # observed fields (from dataset)
    obs_pfs = _num(row.get("pfi_days", np.nan))
    obs_os = _num(row.get("os_days", np.nan))
    obs_pfs_event = None
    obs_os_event = None
    if "pfi_event" in row.index:
        obs_pfs_event = int(_num(row.get("pfi_event", 0), 0))
    if "os_event" in row.index:
        obs_os_event = int(_num(row.get("os_event", 0), 0))

    # comparability helpers: predicted survival probability at the observed time
    S_at_obs_pfs = _interp_at(pred["t_pfs"], pred["S_pfs"], obs_pfs)
    S_at_obs_os  = _interp_at(pred["t_os"],  pred["S_os"],  obs_os)

    # risk assessment
    band_label, band_tone, bullets = risk_assessment(df, row, pred, cohort_median_pfs, cohort_median_os, risk_rule=risk_rule)

    # Header card
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(f"### {pid}  {pill(band_label, band_tone)}", unsafe_allow_html=True)

    # KPI strip: include the metric that prevents the "median vs observed" confusion
    kpi_html = f"""
<div class="kpi-row">
  <div class="kpi"><div class="k">Pred median PFS</div><div class="v">{float(pred["median_pfs"]):.0f} d</div></div>
  <div class="kpi"><div class="k">Pred median OS</div><div class="v">{float(pred["median_os"]):.0f} d</div></div>
  <div class="kpi"><div class="k">Observed PFS / OS</div><div class="v">{_fmt(obs_pfs,0)} / {_fmt(obs_os,0)} d</div></div>
  <div class="kpi"><div class="k">Pred S(t_obs)</div><div class="v">{_fmt(S_at_obs_pfs,2)} / {_fmt(S_at_obs_os,2)}</div></div>
</div>
"""
    st.markdown(kpi_html, unsafe_allow_html=True)
    st.markdown('<div class="muted">Important: Observed PFS/OS is a single patient outcome time; the model outputs a full survival curve distribution. For apples-to-apples comparison, use S(t<sub>observed</sub>) or evaluate calibration/concordance across a held-out cohort.</div>', unsafe_allow_html=True)

    # Top panels
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="subcard">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Patient “card header”</div>', unsafe_allow_html=True)
        hdr = patient_header_fields(row)
        st.markdown(f"- **Age:** {hdr['Age']}")
        st.markdown(f"- **Sex:** {hdr['Sex']}")
        st.markdown(f"- **Stage:** {hdr['Stage']}")
        st.markdown(f"- **Smoking:** {hdr['Smoking']}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="subcard">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Treatment at-a-glance</div>', unsafe_allow_html=True)
        tx = treatment_at_a_glance(row)
        st.markdown(f"- **Treatments present (flags):** {', '.join(tx) if tx else 'Not listed in this dataset'}")
        st.markdown('<div class="muted">These are presence flags derived from case clinical TSVs; this cohort does not reliably provide full dose/time grid C(t).</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Molecular badges
    st.markdown('<div class="subcard">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Molecular & Expression (badges)</div>', unsafe_allow_html=True)
    badges = build_badges(df, row)
    if badges:
        st.markdown("".join(badges), unsafe_allow_html=True)
        st.markdown('<div class="muted">Badges are computed using cohort quantiles (High/Low is relative to this demo cohort).</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="muted">No badge-friendly fields found.</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Risk Assessment box
    st.markdown('<div class="subcard">', unsafe_allow_html=True)
    st.markdown(f'<div class="section-title">Risk Assessment {pill(band_label, band_tone)}</div>', unsafe_allow_html=True)
    for b in bullets:
        st.markdown(f"- {b}")
    st.markdown("</div>", unsafe_allow_html=True)

    # Curves
    if compact:
        # small plots
        fig1 = plot_survival_curve_single(pred["t_pfs"], pred["S_pfs"], "PFS", float(pred["median_pfs"]), obs_pfs, obs_pfs_event)
        st.pyplot(fig1, use_container_width=True)
    else:
        st.markdown('<div class="subcard">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Predicted survival curves</div>', unsafe_allow_html=True)
        cA, cB = st.columns(2)
        with cA:
            fig1 = plot_survival_curve_single(pred["t_pfs"], pred["S_pfs"], "PFS", float(pred["median_pfs"]), obs_pfs, obs_pfs_event)
            st.pyplot(fig1, use_container_width=True)
        with cB:
            fig2 = plot_survival_curve_single(pred["t_os"], pred["S_os"], "OS", float(pred["median_os"]), obs_os, obs_os_event)
            st.pyplot(fig2, use_container_width=True)

        st.markdown('<div class="muted">Dashed line = predicted median (S=0.5). Dotted line = observed event/censor time from TCGA-CDR. Markers indicate whether the observation is an event (circle) or censored (triangle).</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Keep existing Stage-2 detail tabs (do not remove)
    if not compact:
        tabs = st.tabs(["Quick Evidence", "Omics", "Mutations (MAF)", "Clinical", "Biospecimen", "Treatments"])
        with tabs[0]:
            st.write("Use this panel for stakeholder conversations: it gives direct traceability to feature sources.")
            # show a short selected subset
            cols_show = [c for c in [
                "tumor_volume_ml","tumor_longest_diam_mm","n_lesions",
                "immune_score","prolif_score","emt_score","angio_score",
                "CD274_expr","IFNG_expr","MKI67_expr","tmb_proxy",
                "pfi_days","pfi_event","os_days","os_event",
                "tx_had_surgery","tx_had_radiation","tx_had_pharma"
            ] if c in row.index]
            st.dataframe(pd.DataFrame({"Feature": cols_show, "Value": [row[c] for c in cols_show]}), use_container_width=True, hide_index=True)

        with tabs[1]:
            om_cols = [c for c in df.columns if c.endswith("_expr") or c.endswith("_tpm") or c in ["immune_score","prolif_score","emt_score","angio_score"]]
            om_cols = [c for c in om_cols if c in row.index]
            st.dataframe(pd.DataFrame({"Feature": om_cols, "Value": [row[c] for c in om_cols]}), use_container_width=True, hide_index=True)

        with tabs[2]:
            maf_cols = [c for c in df.columns if c.startswith("mut_") or "tmb" in c.lower()]
            maf_cols = [c for c in maf_cols if c in row.index]
            st.dataframe(pd.DataFrame({"Feature": maf_cols, "Value": [row[c] for c in maf_cols]}), use_container_width=True, hide_index=True)

        with tabs[3]:
            cl_cols = [c for c in df.columns if c.startswith("clin_") or c in ["age_at_diagnosis_years","gender","ajcc_pathologic_stage","tobacco_smoking_status"]]
            cl_cols = [c for c in cl_cols if c in row.index]
            st.dataframe(pd.DataFrame({"Feature": cl_cols, "Value": [row[c] for c in cl_cols]}), use_container_width=True, hide_index=True)

        with tabs[4]:
            bio_cols = [c for c in df.columns if c.startswith("bio_")]
            bio_cols = [c for c in bio_cols if c in row.index]
            st.dataframe(pd.DataFrame({"Feature": bio_cols, "Value": [row[c] for c in bio_cols]}), use_container_width=True, hide_index=True)

        with tabs[5]:
            tx_cols = [c for c in df.columns if c.startswith("tx_")]
            tx_cols = [c for c in tx_cols if c in row.index]
            st.dataframe(pd.DataFrame({"Feature": tx_cols, "Value": [row[c] for c in tx_cols]}), use_container_width=True, hide_index=True)

    st.markdown("</div>", unsafe_allow_html=True)  # end card


# -----------------------------
# App entrypoint
# -----------------------------
def main():
    st.set_page_config(page_title="Mevreon – NSCLC Stage-2 Demo", layout="wide", initial_sidebar_state="expanded")
    inject_css()

    st.title("Mevreon NSCLC Digital Twin – Stage-2 Demo")
    st.caption(
        "This demo fuses imaging-derived burden + omics + clinical/biospecimen flags to predict survival curves "
        "(PFS/OS) and present evidence in a single traceable UI."
    )

    # Load artifacts
    try:
        art = load_artifacts(DEFAULT_DATA_PATH, DEFAULT_CKPT_PATH)
    except Exception as e:
        st.error(f"Failed to load inputs: {e}")
        st.stop()

    df = art.df

    # cohort medians for relative banding
    cohort_median_pfs = float(pd.to_numeric(df.get("pfi_days", pd.Series(dtype=float)), errors="coerce").dropna().median()) if "pfi_days" in df.columns else float("nan")
    cohort_median_os  = float(pd.to_numeric(df.get("os_days", pd.Series(dtype=float)), errors="coerce").dropna().median()) if "os_days" in df.columns else float("nan")

    # Sidebar controls
    st.sidebar.header("Mode")
    mode = st.sidebar.radio("View", ["Single patient", "Compare patients"], index=0)

    # Risk classification rule (for demos this prevents "median vs observed" rabbit holes)
    risk_rule_ui = st.sidebar.selectbox(
        "Risk classification rule",
        ["Cohort median predicted PFS (relative)", "12-month PFS probability (absolute)"],
        index=0,
        help="Relative uses cohort median; Absolute uses predicted PFS probability at 12 months."
    )
    risk_rule = "cohort_median" if risk_rule_ui.startswith("Cohort") else "pfs_12m"


    patient_ids = sorted(df["patient_id"].astype(str).unique().tolist())
    search = st.sidebar.text_input("Search patient_id contains", value="")
    if search.strip():
        patient_ids = [p for p in patient_ids if search.strip().lower() in p.lower()]

    if not patient_ids:
        st.sidebar.warning("No patients match your search.")
        st.stop()

    if mode == "Single patient":
        st.sidebar.header("Patient selector")
        pid = st.sidebar.selectbox("Choose patient_id", patient_ids, index=0)
        row = df[df["patient_id"] == pid].iloc[0]
        render_patient_panel(df, row, art, cohort_median_pfs, cohort_median_os, risk_rule=risk_rule, compact=False)

    else:
        st.sidebar.header("Compare")
        selected = st.sidebar.multiselect("Select 2–4 patients", patient_ids, default=patient_ids[:2])
        if len(selected) < 2:
            st.info("Select at least 2 patients to compare.")
            st.stop()
        selected = selected[:4]
        rows = [df[df["patient_id"] == pid].iloc[0] for pid in selected]

        st.markdown("## Patient comparison")
        for i in range(0, len(rows), 2):
            c1, c2 = st.columns(2)
            with c1:
                render_patient_panel(df, rows[i], art, cohort_median_pfs, cohort_median_os, risk_rule=risk_rule, compact=True)
            if i + 1 < len(rows):
                with c2:
                    render_patient_panel(df, rows[i + 1], art, cohort_median_pfs, cohort_median_os, risk_rule=risk_rule, compact=True)

        st.markdown("## Differences (top deltas)")
        st.caption("Shows the most demo-relevant deltas across tumor burden, immune/proliferation scores, TMB proxy, mutation flags, and treatment presence flags.")
        delta = top_differences(df, rows[0], rows[1], max_items=10)
        st.dataframe(delta, use_container_width=True, hide_index=True)

        st.markdown('<div class="muted">Tip for VC/Pharma: narrate why curves differ using these deltas (burden + immune + TMB + driver mutations), not raw report pages.</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
