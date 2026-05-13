#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mevreon NSCLC Stage-2 Demo — Multimodal Fusion → PFS/OS Forecast (Streamlit)

This app is designed to work with the existing Stage-2 training artifacts:
- Checkpoint: models/fno_survival_stage2_pfs_os.pt
- Features CSV: data_out/luad_features_with_imaging.csv

Key UX additions (requested):
- Patient card header (demographics + treatment at-a-glance)
- Molecular & Expression panel with badges (High/Low/Hot/Cold)
- Risk Assessment box with 3–5 evidence-tied bullets
- Compare view: two patient panels + optional “Top deltas” differences row
- Curves: simplified legend, predicted median line, observed marker/line; PFS & OS tabs
"""

from __future__ import annotations

import os
import math
import inspect
import importlib.util
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import pandas as pd
import torch
import streamlit as st
import matplotlib.pyplot as plt


# ---------------------------
# Defaults (override in sidebar)
# ---------------------------
DEFAULT_DATA_CSV = "data_out/luad_features_with_imaging.csv"
DEFAULT_CKPT = "models/fno_survival_stage2_pfs_os.pt"
DEFAULT_TRAIN_SCRIPT = "scripts/07_train_fno_survival_stage2.py"


# ---------------------------
# Styling
# ---------------------------
CSS = """
<style>
/* reduce padding */
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
/* headers */
h1, h2, h3 { letter-spacing: 0.2px; }
/* cards */
.me-card {
  border: 1px solid rgba(255,255,255,0.12);
  border-radius: 14px;
  padding: 14px 14px;
  background: rgba(255,255,255,0.04);
}
.me-subtle {
  color: rgba(255,255,255,0.7);
  font-size: 0.92rem;
}
.me-kpi {
  font-size: 1.55rem;
  font-weight: 700;
  line-height: 1.1;
}
.me-kpi-label {
  color: rgba(255,255,255,0.70);
  font-size: 0.85rem;
  margin-bottom: 4px;
}
.me-row { display: flex; gap: 14px; flex-wrap: wrap; }
.me-pill {
  display: inline-block;
  padding: 3px 10px;
  border-radius: 999px;
  border: 1px solid rgba(255,255,255,0.16);
  background: rgba(255,255,255,0.06);
  font-size: 0.85rem;
  margin-right: 6px;
  margin-bottom: 6px;
}
.me-badge {
  display:inline-block;
  padding: 2px 10px;
  border-radius: 999px;
  font-weight: 700;
  font-size: 0.85rem;
  border: 1px solid rgba(255,255,255,0.14);
}
.me-badge.red { background: rgba(255,70,70,0.22); color: rgb(255,170,170); }
.me-badge.green { background: rgba(90,255,140,0.18); color: rgb(170,255,200); }
.me-badge.blue { background: rgba(90,160,255,0.18); color: rgb(170,210,255); }
.me-badge.orange { background: rgba(255,165,70,0.18); color: rgb(255,220,180); }
.me-badge.gray { background: rgba(255,255,255,0.12); color: rgba(255,255,255,0.86); }

.me-riskbox {
  border-left: 4px solid rgba(255,255,255,0.22);
  padding: 10px 12px;
  border-radius: 10px;
  background: rgba(255,255,255,0.04);
}

.me-small { font-size: 0.9rem; color: rgba(255,255,255,0.75); }

div[data-testid="stTabs"] button[role="tab"] {
  padding-top: 6px; padding-bottom: 6px;
}
</style>
"""


# ---------------------------
# Utilities
# ---------------------------
# -----------------------------
# Compatibility helpers
# -----------------------------
def _strip_state_dict_metadata(sd: dict) -> dict:
    """Some training runs may accidentally save a state_dict with an explicit '_metadata' key.
    This breaks strict loading; strip it for robustness."""
    if isinstance(sd, dict) and "_metadata" in sd:
        sd = {k: v for k, v in sd.items() if k != "_metadata"}
    return sd

def _patch_encoder_squeeze(model: torch.nn.Module) -> None:
    """If the model's encoder returns shape [B,1,ctx] for a single item (common when input is
    accidentally 3D), squeeze the singleton dimension so forward() matches training expectations."""
    if not hasattr(model, "encoder"):
        return
    enc = getattr(model, "encoder")
    if not isinstance(enc, torch.nn.Module):
        return

    class _EncoderSqueezeWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module):
            super().__init__()
            self.inner = inner
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.inner(x)
            if isinstance(y, torch.Tensor) and y.dim() == 3 and y.shape[1] == 1:
                y = y.squeeze(1)
            return y

    # Avoid double-wrapping
    if enc.__class__.__name__ != "_EncoderSqueezeWrapper":
        setattr(model, "encoder", _EncoderSqueezeWrapper(enc))

def _safe_torch_load(path: str, map_location: str = "cpu") -> Any:
    """Torch 2.6 changed weights_only default; be explicit and compatible."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        # Older torch versions do not accept weights_only
        return torch.load(path, map_location=map_location)


def _median_time(t: np.ndarray, S: np.ndarray, threshold: float = 0.5) -> float:
    """Return first time when survival <= threshold, else last time."""
    idx = np.where(S <= threshold)[0]
    if len(idx) == 0:
        return float(t[-1])
    return float(t[int(idx[0])])


def _moving_average(x: np.ndarray, k: int = 5) -> np.ndarray:
    if k <= 1:
        return x
    k = int(k)
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    w = np.ones(k, dtype=np.float32) / float(k)
    return np.convolve(xp, w, mode="valid")


def _percentile_bands(series: pd.Series) -> Tuple[float, float]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 3:
        return (float("nan"), float("nan"))
    return (float(np.quantile(s, 0.33)), float(np.quantile(s, 0.66)))


def _band_label(val: float, lo: float, hi: float, labels=("Low", "Moderate", "High")) -> str:
    if not np.isfinite(val) or not np.isfinite(lo) or not np.isfinite(hi):
        return labels[1]
    if val <= lo:
        return labels[0]
    if val >= hi:
        return labels[2]
    return labels[1]


def _badge_html(text: str, kind: str) -> str:
    # kind: red/green/blue/orange/gray
    return f'<span class="me-badge {kind}">{text}</span>'


def _pill(text: str) -> str:
    return f'<span class="me-pill">{text}</span>'


def _fmt_days(x: Any) -> str:
    try:
        if pd.isna(x):
            return "—"
        return f"{int(round(float(x))):,d} d"
    except Exception:
        return "—"


def _fmt_float(x: Any, nd: int = 2) -> str:
    try:
        if pd.isna(x):
            return "—"
        return f"{float(x):.{nd}f}"
    except Exception:
        return "—"


def _pick_first(row: pd.Series, keys: List[str]) -> Optional[Any]:
    for k in keys:
        if k in row and pd.notna(row[k]):
            return row[k]
    return None


# ---------------------------
# Data / model loading
# ---------------------------
@st.cache_data(show_spinner=False)
def load_features_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # normalize patient_id column name if needed
    if "patient_id" not in df.columns:
        for cand in ["case_id", "submitter_id", "bcr_patient_barcode", "case_submitter_id"]:
            if cand in df.columns:
                df = df.rename(columns={cand: "patient_id"})
                break
    if "patient_id" not in df.columns:
        raise KeyError("Could not find 'patient_id' column in features CSV.")
    return df


def _import_training_module(train_script_path: str):
    p = Path(train_script_path)
    if not p.exists():
        raise FileNotFoundError(
            f"Training script not found at {train_script_path}. "
            f"Expected to import Stage2SurvivalModel from it."
        )
    spec = importlib.util.spec_from_file_location("stage2_train_module", str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import from {train_script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    if not hasattr(mod, "Stage2SurvivalModel"):
        raise AttributeError(f"{train_script_path} does not define Stage2SurvivalModel.")
    return mod


@st.cache_resource(show_spinner=False)
def load_checkpoint_and_model(
    ckpt_path: str,
    train_script_path: str,
    device_str: str = "cpu",
):
    ckpt = _safe_torch_load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise TypeError(f"Checkpoint must be a dict, got {type(ckpt)}")

    feature_cols = ckpt.get("feature_cols")
    if feature_cols is None:
        raise KeyError("Checkpoint missing 'feature_cols'.")

    mu = np.asarray(ckpt.get("mu"), dtype=np.float32)
    sd = np.asarray(ckpt.get("sd"), dtype=np.float32)
    t_steps = int(ckpt.get("t_steps", 256))
    tmax_pfs = float(ckpt.get("tmax_pfs", 2000.0))
    tmax_os = float(ckpt.get("tmax_os", 4000.0))

    state_dict = ckpt.get("state_dict") or ckpt.get("model_state_dict")
    state_dict = _strip_state_dict_metadata(state_dict)
    if state_dict is None:
        raise KeyError("Checkpoint missing 'state_dict' or 'model_state_dict'.")

    # Remove stray metadata key if present
    if isinstance(state_dict, dict) and "_metadata" in state_dict:
        state_dict = dict(state_dict)
        state_dict.pop("_metadata", None)

    # Import model class from training script (keeps architecture identical)
    mod = _import_training_module(train_script_path)
    Stage2SurvivalModel = getattr(mod, "Stage2SurvivalModel")

    # Instantiate with a robust signature check
    sig = inspect.signature(Stage2SurvivalModel)
    kwargs = {}
    if "n_features" in sig.parameters:
        kwargs["n_features"] = len(feature_cols)
    if "t_steps" in sig.parameters:
        kwargs["t_steps"] = t_steps

    model = Stage2SurvivalModel(**kwargs)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    _patch_encoder_squeeze(model)
    # strict=False is used because some torch/neuralop versions store extra keys; we keep robustness.
    # But if there are shape mismatches, load_state_dict will still throw.

    device = torch.device(device_str)
    model.to(device)
    model.eval()

    meta = {
        "feature_cols": list(feature_cols),
        "mu": mu,
        "sd": sd,
        "t_steps": t_steps,
        "tmax_pfs": tmax_pfs,
        "tmax_os": tmax_os,
        "ckpt": ckpt,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }
    return model, meta


# ---------------------------
# Inference
# ---------------------------
@torch.no_grad()
def predict_patient_curves(
    model: torch.nn.Module,
    meta: Dict[str, Any],
    row: pd.Series,
    device_str: str = "cpu",
    smooth_plot: bool = True,
) -> Dict[str, Any]:
    feature_cols = meta["feature_cols"]
    mu = meta["mu"]
    sd = meta["sd"]
    t_steps = int(meta["t_steps"])
    tmax_pfs = float(meta["tmax_pfs"])
    tmax_os = float(meta["tmax_os"])

    # features vector in correct order
    x = np.array([row.get(c, np.nan) for c in feature_cols], dtype=np.float32)
    # replace NaNs with cohort mean (mu) to avoid blowing up
    nan_mask = ~np.isfinite(x)
    if nan_mask.any():
        x[nan_mask] = mu[nan_mask] if mu.shape == x.shape else 0.0

    # standardize
    sd_safe = np.where(sd == 0, 1.0, sd).astype(np.float32)
    xz = (x - mu) / sd_safe

    device = torch.device(device_str)
    x_t = torch.from_numpy(xz).to(device=device, dtype=torch.float32).unsqueeze(0)  # [1,F]

    # normalized time grid for the model
    t_grid = torch.linspace(0.0, 1.0, t_steps, device=device, dtype=torch.float32)  # [T]

    # Some training variants define forward(x, t_grid). Others forward(x).
    try:
        out = model(x_t, t_grid)  # type: ignore[misc]
    except TypeError:
        out = model(x_t)  # type: ignore[misc]

    # parse outputs into hazard sequences
    h_pfs = None
    h_os = None

    if isinstance(out, dict):
        # common keys
        for k in ["h_pfs", "hazard_pfs", "pfs_hazard", "pfs"]:
            if k in out:
                h_pfs = out[k]
                break
        for k in ["h_os", "hazard_os", "os_hazard", "os"]:
            if k in out:
                h_os = out[k]
                break
    elif isinstance(out, (tuple, list)) and len(out) >= 2:
        h_pfs, h_os = out[0], out[1]
    elif torch.is_tensor(out):
        # could be [B,T,2] or [B,2,T] or [B,T]
        if out.ndim == 3 and out.shape[-1] == 2:
            h_pfs = out[..., 0]
            h_os = out[..., 1]
        elif out.ndim == 3 and out.shape[1] == 2:
            h_pfs = out[:, 0, :]
            h_os = out[:, 1, :]
        elif out.ndim == 2:
            h_pfs = out
        else:
            # last resort: flatten to [T]
            h_pfs = out.view(out.shape[0], -1)

    if h_pfs is None:
        raise RuntimeError("Model output did not include PFS hazard sequence.")

    # squeeze and move to cpu numpy
    h_pfs = h_pfs.squeeze(0).detach().float().cpu().numpy()
    if h_os is not None:
        h_os = h_os.squeeze(0).detach().float().cpu().numpy()

    # hazards should be non-negative; clamp for numerical stability (plot only)
    h_pfs = np.clip(h_pfs, 1e-8, 1e6)
    if h_os is not None:
        h_os = np.clip(h_os, 1e-8, 1e6)

    # Survival from hazard: S(t)=exp(-∫h dt) using Riemann sum
    t_days_pfs = np.linspace(0.0, tmax_pfs, t_steps, dtype=np.float32)
    dt_pfs = float(tmax_pfs) / float(max(t_steps - 1, 1))
    H_pfs = np.cumsum(h_pfs) * dt_pfs
    S_pfs = np.exp(-H_pfs)

    pred_median_pfs = _median_time(t_days_pfs, S_pfs, threshold=0.5)
    pfs_12m = float(np.interp(365.0, t_days_pfs, S_pfs))

    # OS
    S_os = None
    pred_median_os = None
    os_12m = None
    t_days_os = None
    if h_os is not None:
        t_days_os = np.linspace(0.0, tmax_os, t_steps, dtype=np.float32)
        dt_os = float(tmax_os) / float(max(t_steps - 1, 1))
        H_os = np.cumsum(h_os) * dt_os
        S_os = np.exp(-H_os)
        pred_median_os = _median_time(t_days_os, S_os, threshold=0.5)
        os_12m = float(np.interp(365.0, t_days_os, S_os))

    # Optional smoothing for display (does not change medians shown unless you decide to)
    if smooth_plot:
        S_pfs_plot = _moving_average(S_pfs, k=7)
        if S_os is not None:
            S_os_plot = _moving_average(S_os, k=7)
        else:
            S_os_plot = None
    else:
        S_pfs_plot = S_pfs
        S_os_plot = S_os

    return {
        "t_pfs": t_days_pfs,
        "S_pfs": S_pfs,
        "S_pfs_plot": S_pfs_plot,
        "pred_median_pfs": float(pred_median_pfs),
        "pfs_12m": float(pfs_12m),
        "t_os": t_days_os,
        "S_os": S_os,
        "S_os_plot": S_os_plot,
        "pred_median_os": None if pred_median_os is None else float(pred_median_os),
        "os_12m": None if os_12m is None else float(os_12m),
    }


# ---------------------------
# Evidence logic (badges & bullets)
# ---------------------------
def compute_badges(df: pd.DataFrame, row: pd.Series) -> Dict[str, Any]:
    # Variables used in the UI
    tmb = float(row.get("tmb_proxy", np.nan))
    pdl1 = float(row.get("CD274_expr", np.nan))  # PD-L1 proxy
    immune = float(row.get("immune_score", np.nan))
    prolif = float(row.get("proliferation_score", np.nan))
    hypoxia = float(row.get("hypoxia_score", np.nan))
    emt = float(row.get("emt_score", np.nan))

    # Cohort percentiles to map into Low/Moderate/High
    tmb_lo, tmb_hi = _percentile_bands(df["tmb_proxy"]) if "tmb_proxy" in df.columns else (np.nan, np.nan)
    pdl1_lo, pdl1_hi = _percentile_bands(df["CD274_expr"]) if "CD274_expr" in df.columns else (np.nan, np.nan)
    imm_lo, imm_hi = _percentile_bands(df["immune_score"]) if "immune_score" in df.columns else (np.nan, np.nan)
    prol_lo, prol_hi = _percentile_bands(df["proliferation_score"]) if "proliferation_score" in df.columns else (np.nan, np.nan)
    hyp_lo, hyp_hi = _percentile_bands(df["hypoxia_score"]) if "hypoxia_score" in df.columns else (np.nan, np.nan)
    emt_lo, emt_hi = _percentile_bands(df["emt_score"]) if "emt_score" in df.columns else (np.nan, np.nan)

    tmb_band = _band_label(tmb, tmb_lo, tmb_hi)
    pdl1_band = _band_label(pdl1, pdl1_lo, pdl1_hi)
    immune_band = _band_label(immune, imm_lo, imm_hi, labels=("Cold", "Intermediate", "Hot"))
    prolif_band = _band_label(prolif, prol_lo, prol_hi)
    hypoxia_band = _band_label(hypoxia, hyp_lo, hyp_hi)
    emt_band = _band_label(emt, emt_lo, emt_hi)

    # Key mutation heuristic
    mut_cols = [c for c in df.columns if c.startswith("mut_")]
    key_mut = None
    if mut_cols:
        # Prefer classic LUAD drivers if present
        pref = ["mut_EGFR", "mut_KRAS", "mut_ALK", "mut_STK11", "mut_TP53", "mut_CDKN2A"]
        ordered = [c for c in pref if c in mut_cols] + [c for c in mut_cols if c not in pref]
        for c in ordered:
            try:
                if int(row.get(c, 0)) == 1:
                    key_mut = c.replace("mut_", "")
                    break
            except Exception:
                pass

    return {
        "tmb": tmb,
        "pdl1": pdl1,
        "immune": immune,
        "prolif": prolif,
        "hypoxia": hypoxia,
        "emt": emt,
        "tmb_band": tmb_band,
        "pdl1_band": pdl1_band,
        "immune_band": immune_band,
        "prolif_band": prolif_band,
        "hypoxia_band": hypoxia_band,
        "emt_band": emt_band,
        "key_mut": key_mut,
    }


def risk_label_from_profile(pred: Dict[str, Any], risk_mode: str) -> Tuple[str, str]:
    """
    Return (label, colorKind).
    risk_mode:
      - "Absolute (PFS@12mo)"
      - "Absolute (Median PFS)"
    """
    if risk_mode.startswith("Absolute (PFS@12mo)"):
        p = float(pred["pfs_12m"])
        # Clinically intuitive: <50% progression-free at 12 months => high-risk
        if p < 0.50:
            return ("High-risk", "red")
        return ("Lower-risk", "green")

    # Absolute median threshold (simple)
    med = float(pred["pred_median_pfs"])
    if med < 365.0:
        return ("High-risk", "red")
    return ("Lower-risk", "green")


def risk_label_vs_cohort(pred: Dict[str, Any], cohort_median_pfs: float) -> Tuple[str, str]:
    med = float(pred["pred_median_pfs"])
    if med < float(cohort_median_pfs):
        return ("High-risk", "red")
    return ("Lower-risk", "green")


def build_risk_bullets(df: pd.DataFrame, row: pd.Series, badges: Dict[str, Any]) -> List[str]:
    bullets: List[str] = []

    # Imaging burden
    if "tumor_volume_ml" in df.columns and pd.notna(row.get("tumor_volume_ml", np.nan)):
        vol = float(row["tumor_volume_ml"])
        lo, hi = _percentile_bands(df["tumor_volume_ml"])
        band = _band_label(vol, lo, hi)
        if band == "High":
            bullets.append("High tumor burden (tumor volume in top tercile).")
        elif band == "Low":
            bullets.append("Low tumor burden (tumor volume in bottom tercile).")

    # Immune / PD-L1 / TMB
    if badges["immune_band"] == "Hot" and badges["tmb_band"] == "High":
        bullets.append("Immunogenic profile: immune-hot + high TMB proxy.")
    elif badges["immune_band"] == "Cold":
        bullets.append("Immune-cold signature suggests lower endogenous anti-tumor activity.")

    if badges["pdl1_band"] == "High":
        bullets.append("PD-L1 proxy (CD274) is high vs cohort distribution.")

    # Aggressiveness signatures
    if badges["hypoxia_band"] == "High":
        bullets.append("High hypoxia signature can correlate with aggressive biology and resistance.")
    if badges["prolif_band"] == "High":
        bullets.append("High proliferation signature indicates faster growth kinetics.")
    if badges["emt_band"] == "High":
        bullets.append("High EMT/invasion signature can associate with metastatic potential.")

    # Driver mutation cue
    if badges.get("key_mut"):
        bullets.append(f"Driver mutation detected: {badges['key_mut']} (useful for stratification and virtual arms).")

    # Treatment flags (presence only)
    tx_any = row.get("tx_types_any", None)
    if isinstance(tx_any, str) and tx_any.strip():
        bullets.append(f"Recorded treatment modalities present: {tx_any}.")

    # Keep 3–5 max
    if len(bullets) < 3:
        bullets.append("Evidence shown here is for explainability; final risk is driven by the model’s learned mapping.")
    return bullets[:5]


# ---------------------------
# Plotting
# ---------------------------
def plot_survival_curve(
    t: np.ndarray,
    S_plot: np.ndarray,
    pred_median: float,
    observed_time: Optional[float],
    observed_event: Optional[int],
    title: str,
    show_cohort_median: Optional[float] = None,
) -> plt.Figure:
    fig = plt.figure(figsize=(7.6, 4.4), dpi=140)
    ax = fig.add_subplot(111)

    ax.plot(t, S_plot, linewidth=2.2, label="Predicted survival S(t)")

    # predicted median line
    ax.axvline(pred_median, linestyle="--", linewidth=1.6, label="Predicted median")

    # observed marker: line + marker
    if observed_time is not None and np.isfinite(observed_time):
        ax.axvline(float(observed_time), linestyle=":", linewidth=1.6, label="Observed time")
        if observed_event is not None:
            y = float(np.interp(float(observed_time), t, S_plot))
            # circle if event, triangle if censored/unknown
            if int(observed_event) == 1:
                ax.scatter([observed_time], [y], s=42, marker="o", zorder=4, label="Observed event")
            else:
                ax.scatter([observed_time], [y], s=56, marker="^", zorder=4, label="Observed (censored/unknown)")

    # cohort median (optional)
    if show_cohort_median is not None and np.isfinite(show_cohort_median):
        ax.axvline(float(show_cohort_median), linestyle="--", linewidth=1.0, alpha=0.55, label="Cohort median (obs)")

    ax.set_title(title)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.25)

    # keep legend compact
    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    fig.tight_layout()
    return fig


# ---------------------------
# UI rendering blocks
# ---------------------------
def render_patient_header(df: pd.DataFrame, row: pd.Series, risk_label: str, risk_kind: str):
    pid = row["patient_id"]
    split = row.get("split", "—")
    age_days = _pick_first(row, ["age_at_dx_days", "age_at_diagnosis_days", "age_at_dx"])
    age_years = None
    try:
        if age_days is not None and pd.notna(age_days):
            age_years = float(age_days) / 365.25
    except Exception:
        age_years = None
    sex = _pick_first(row, ["gender", "sex"])
    stage = _pick_first(row, ["ajcc_pathologic_stage", "ajcc_stage", "tumor_stage"])

    tx_types = row.get("tx_types_any", "")
    tx_types = tx_types if isinstance(tx_types, str) and tx_types.strip() else "—"

    left = []
    if age_years is not None:
        left.append(_pill(f"Age: {age_years:.0f}"))
    if sex is not None and pd.notna(sex):
        left.append(_pill(f"Sex: {str(sex)}"))
    if stage is not None and pd.notna(stage):
        left.append(_pill(f"Stage: {str(stage)}"))
    left.append(_pill(f"Treatments: {tx_types}"))

    st.markdown(
        f"""
        <div class="me-card">
          <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:14px;">
            <div>
              <div style="font-size:1.15rem; font-weight:800;">{pid} <span class="me-subtle">· {split}</span></div>
              <div style="margin-top:8px;">{''.join(left)}</div>
            </div>
            <div style="text-align:right;">
              <div class="me-subtle">Risk</div>
              {_badge_html(risk_label, risk_kind)}
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpis(pred: Dict[str, Any], row: pd.Series):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="me-kpi-label">Pred median PFS</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="me-kpi">{_fmt_days(pred["pred_median_pfs"])}</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="me-kpi-label">Pred median OS</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="me-kpi">{_fmt_days(pred.get("pred_median_os"))}</div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="me-kpi-label">Observed PFS / OS</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="me-kpi">{_fmt_days(row.get("pfi_days"))} / {_fmt_days(row.get("os_days"))}</div>',
            unsafe_allow_html=True,
        )


def render_molecular_panel(df: pd.DataFrame, row: pd.Series, badges: Dict[str, Any]):
    # choose badge colors
    tmb_kind = "red" if badges["tmb_band"] == "High" else ("green" if badges["tmb_band"] == "Low" else "gray")
    pdl1_kind = "red" if badges["pdl1_band"] == "High" else ("green" if badges["pdl1_band"] == "Low" else "gray")
    immune_kind = "red" if badges["immune_band"] == "Hot" else ("blue" if badges["immune_band"] == "Cold" else "gray")
    prol_kind = "orange" if badges["prolif_band"] == "High" else ("green" if badges["prolif_band"] == "Low" else "gray")
    hyp_kind = "red" if badges["hypoxia_band"] == "High" else ("green" if badges["hypoxia_band"] == "Low" else "gray")
    emt_kind = "orange" if badges["emt_band"] == "High" else ("green" if badges["emt_band"] == "Low" else "gray")

    key_mut = badges.get("key_mut") or "—"

    st.markdown(
        f"""
        <div class="me-card">
          <div style="font-weight:800; margin-bottom:10px;">Molecular & Expression</div>
          <div class="me-row">
            <div>
              <div class="me-subtle">TMB proxy</div>
              <div style="margin-top:4px;">
                <span style="font-weight:800;">{_fmt_float(badges["tmb"], 2)}</span>
                &nbsp;{_badge_html(badges["tmb_band"], tmb_kind)}
              </div>
            </div>
            <div>
              <div class="me-subtle">PD-L1 proxy (CD274)</div>
              <div style="margin-top:4px;">
                <span style="font-weight:800;">{_fmt_float(badges["pdl1"], 1)}</span>
                &nbsp;{_badge_html(badges["pdl1_band"], pdl1_kind)}
              </div>
            </div>
            <div>
              <div class="me-subtle">Immune state</div>
              <div style="margin-top:4px;">
                {_badge_html(badges["immune_band"], immune_kind)}
              </div>
            </div>
            <div>
              <div class="me-subtle">Proliferation</div>
              <div style="margin-top:4px;">
                {_badge_html(badges["prolif_band"], prol_kind)}
              </div>
            </div>
            <div>
              <div class="me-subtle">Hypoxia</div>
              <div style="margin-top:4px;">
                {_badge_html(badges["hypoxia_band"], hyp_kind)}
              </div>
            </div>
            <div>
              <div class="me-subtle">EMT</div>
              <div style="margin-top:4px;">
                {_badge_html(badges["emt_band"], emt_kind)}
              </div>
            </div>
            <div>
              <div class="me-subtle">Key mutation</div>
              <div style="margin-top:4px; font-weight:800;">{key_mut}</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_box(bullets: List[str]):
    st.markdown(
        f"""
        <div class="me-riskbox">
          <div style="font-weight:800; margin-bottom:6px;">Risk assessment (evidence)</div>
          <ul style="margin-top:6px; margin-bottom:4px;">
            {''.join([f"<li class='me-small'>{b}</li>" for b in bullets])}
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_feature_table(row: pd.Series, cols: List[str], title: str):
    sub = pd.DataFrame({"feature": cols, "value": [row.get(c, np.nan) for c in cols]})
    st.markdown(f"**{title}**")
    st.dataframe(sub, use_container_width=True, hide_index=True)


def render_patient_panel(
    df: pd.DataFrame,
    model: torch.nn.Module,
    meta: Dict[str, Any],
    patient_id: str,
    device_str: str,
    risk_mode: str,
    risk_ref: str,
    smooth_plot: bool,
    cohort_median_pfs: float,
    cohort_median_os: float,
):
    row = df[df["patient_id"] == patient_id].iloc[0]

    pred = predict_patient_curves(model, meta, row, device_str=device_str, smooth_plot=smooth_plot)
    badges = compute_badges(df, row)

    if risk_ref == "Patient profile":
        risk_label, risk_kind = risk_label_from_profile(pred, risk_mode)
    else:
        risk_label, risk_kind = risk_label_vs_cohort(pred, cohort_median_pfs)

    render_patient_header(df, row, risk_label, risk_kind)
    render_kpis(pred, row)

    # Tabs: curve | evidence tables
    tabs = st.tabs(["Forecast curves", "Evidence"])
    with tabs[0]:
        t1, t2 = st.tabs(["PFS", "OS"])
        with t1:
            fig = plot_survival_curve(
                t=pred["t_pfs"],
                S_plot=pred["S_pfs_plot"],
                pred_median=pred["pred_median_pfs"],
                observed_time=float(row.get("pfi_days", np.nan)) if pd.notna(row.get("pfi_days", np.nan)) else None,
                observed_event=int(row.get("pfi_event", 1)) if pd.notna(row.get("pfi_event", np.nan)) else None,
                title="PFS survival forecast (predicted) + observed marker",
                show_cohort_median=cohort_median_pfs,
            )
            st.pyplot(fig, use_container_width=True)

        with t2:
            if pred.get("S_os") is None:
                st.info("OS prediction not available from this checkpoint/model.")
            else:
                fig = plot_survival_curve(
                    t=pred["t_os"],
                    S_plot=pred["S_os_plot"],
                    pred_median=float(pred["pred_median_os"]),
                    observed_time=float(row.get("os_days", np.nan)) if pd.notna(row.get("os_days", np.nan)) else None,
                    observed_event=int(row.get("os_event", 1)) if pd.notna(row.get("os_event", np.nan)) else None,
                    title="OS survival forecast (predicted) + observed marker",
                    show_cohort_median=cohort_median_os,
                )
                st.pyplot(fig, use_container_width=True)

        bullets = build_risk_bullets(df, row, badges)
        render_risk_box(bullets)

    with tabs[1]:
        render_molecular_panel(df, row, badges)

        # Evidence tables (top subset)
        colA, colB = st.columns(2)

        with colA:
            imaging_cols = [c for c in ["tumor_volume_ml", "tumor_longest_diam_mm", "rad_firstorder_mean", "rad_glcm_entropy"] if c in df.columns]
            if imaging_cols:
                render_feature_table(row, imaging_cols, "Imaging-derived")
            omics_cols = [c for c in ["EGFR_expr", "KRAS_expr", "ALK_expr", "STK11_expr", "TP53_expr", "CD274_expr", "MYC_expr", "CDKN2A_expr"] if c in df.columns]
            if omics_cols:
                render_feature_table(row, omics_cols, "RNA expression (subset)")

        with colB:
            mut_cols = [c for c in df.columns if c.startswith("mut_")]
            mut_subset = [c for c in ["mut_EGFR", "mut_KRAS", "mut_ALK", "mut_STK11", "mut_TP53", "mut_CDKN2A"] if c in df.columns]
            if mut_subset:
                render_feature_table(row, mut_subset + (["tmb_proxy"] if "tmb_proxy" in df.columns else []), "Mutations + TMB")
            clin_cols = [c for c in ["age_at_dx_days", "gender", "ajcc_pathologic_stage"] if c in df.columns]
            tx_cols = [c for c in ["tx_had_surgery", "tx_had_radiation", "tx_had_pharma", "tx_intent_any", "tx_types_any"] if c in df.columns]
            show_cols = clin_cols + tx_cols
            if show_cols:
                render_feature_table(row, show_cols, "Clinical + treatment")

    return pred


def compute_top_deltas(df: pd.DataFrame, pid_a: str, pid_b: str, keys: List[str], k: int = 10) -> pd.DataFrame:
    ra = df[df["patient_id"] == pid_a].iloc[0]
    rb = df[df["patient_id"] == pid_b].iloc[0]

    rows = []
    for key in keys:
        va = ra.get(key, np.nan)
        vb = rb.get(key, np.nan)
        if pd.isna(va) and pd.isna(vb):
            continue
        # numeric delta
        try:
            fa = float(va)
            fb = float(vb)
            rows.append((key, fa, fb, abs(fa - fb)))
        except Exception:
            # categorical difference
            rows.append((key, str(va), str(vb), 1.0 if str(va) != str(vb) else 0.0))

    ddf = pd.DataFrame(rows, columns=["feature", pid_a, pid_b, "delta_mag"])
    ddf = ddf.sort_values("delta_mag", ascending=False).head(k)
    return ddf.drop(columns=["delta_mag"])


# ---------------------------
# Main
# ---------------------------
def main():
    st.set_page_config(page_title="Mevreon NSCLC Stage-2 Demo", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    st.title("Mevreon NSCLC Stage-2 Demo — Multimodal Fusion → PFS/OS Forecast")
    st.markdown(
        "<div class='me-subtle'>Prototype on TCGA-LUAD-style inputs. Value: end-to-end fusion (imaging + RNA + mutations + clinical/biospecimen) "
        "with survival forecasting and evidence surfaced alongside the curves.</div>",
        unsafe_allow_html=True,
    )

    # Sidebar
    st.sidebar.header("Data / Model")
    data_csv = st.sidebar.text_input("Features CSV", value=DEFAULT_DATA_CSV)
    ckpt_path = st.sidebar.text_input("Model checkpoint", value=DEFAULT_CKPT)
    train_script_path = st.sidebar.text_input("Training script (for model class)", value=DEFAULT_TRAIN_SCRIPT)

    device = st.sidebar.selectbox("Device", options=["cpu", "cuda"], index=0)
    if device == "cuda" and not torch.cuda.is_available():
        st.sidebar.warning("CUDA not available; using CPU.")
        device = "cpu"

    st.sidebar.divider()
    st.sidebar.header("Risk labeling")
    risk_ref = st.sidebar.selectbox("Risk reference", options=["Patient profile", "Cohort-relative"], index=0)
    risk_mode = st.sidebar.selectbox("Risk mode", options=["Absolute (PFS@12mo)", "Absolute (Median PFS)"], index=0)
    smooth_plot = st.sidebar.checkbox("Smooth curves (display only)", value=True)

    st.sidebar.divider()
    st.sidebar.header("Patient selection")
    mode = st.sidebar.radio("Mode", options=["Single patient", "Compare patients"], index=0)

    # Load inputs
    try:
        df = load_features_csv(data_csv)
        # Cohort medians from observed data
        cohort_median_pfs = float(np.median(pd.to_numeric(df.get("pfi_days", pd.Series([])), errors="coerce").dropna())) if "pfi_days" in df.columns else float("nan")
        cohort_median_os = float(np.median(pd.to_numeric(df.get("os_days", pd.Series([])), errors="coerce").dropna())) if "os_days" in df.columns else float("nan")

        model, meta = load_checkpoint_and_model(ckpt_path, train_script_path, device_str=device)
    except Exception as e:
        st.error(f"Failed to load inputs: {e}")
        st.stop()

    # Patient list table in sidebar
    show_cols = ["patient_id"]
    for c in ["split", "pfi_days", "pfi_event", "os_days", "os_event"]:
        if c in df.columns:
            show_cols.append(c)
    st.sidebar.dataframe(df[show_cols].copy(), use_container_width=True, hide_index=True, height=200)

    st.sidebar.text_input("Search patient_id (contains)", value="", key="search_pid")
    query = st.session_state.get("search_pid", "").strip().lower()

    pats = df["patient_id"].astype(str).tolist()
    if query:
        pats = [p for p in pats if query in p.lower()]

    if mode == "Single patient":
        sel = st.sidebar.selectbox("Choose a patient", options=pats, index=0 if pats else None)

        st.subheader("Single patient view")
        if sel:
            render_patient_panel(
                df=df,
                model=model,
                meta=meta,
                patient_id=sel,
                device_str=device,
                risk_mode=risk_mode,
                risk_ref=risk_ref,
                smooth_plot=smooth_plot,
                cohort_median_pfs=cohort_median_pfs,
                cohort_median_os=cohort_median_os,
            )

            # Explanation: median vs observed
            with st.expander("How to explain predicted median vs observed time (VC/Pharma talk-track)"):
                st.markdown(
                    """
- **Observed PFS/OS** is a single historical timepoint for that patient (event or censoring) from the cohort table.  
- The model outputs a **full survival distribution** \(S(t)\), not a single time.  
- We summarize that distribution using the **predicted median** (the time when \(S(t)=0.5\)).  
- On the plot:  
  - **Solid curve** = predicted survival probability over time.  
  - **Dashed vertical** = predicted median (where the curve crosses 0.5).  
  - **Dotted vertical** = observed patient time (circle = event, triangle = censored/unknown).  
This is the standard way survival models are reported clinically: distribution + summary statistic + observed anchor.
                    """
                )

    else:
        st.subheader("Compare patients")

        # Choose up to 2 for side-by-side panels (keeps the UI clean)
        c_left, c_right = st.columns([1, 1])
        with c_left:
            pA = st.selectbox("Patient A", options=pats, index=0 if pats else None, key="pA")
        with c_right:
            pB = st.selectbox("Patient B", options=pats, index=1 if len(pats) > 1 else 0, key="pB")

        if pA and pB:
            col1, col2 = st.columns(2)
            with col1:
                render_patient_panel(
                    df=df,
                    model=model,
                    meta=meta,
                    patient_id=pA,
                    device_str=device,
                    risk_mode=risk_mode,
                    risk_ref=risk_ref,
                    smooth_plot=smooth_plot,
                    cohort_median_pfs=cohort_median_pfs,
                    cohort_median_os=cohort_median_os,
                )
            with col2:
                render_patient_panel(
                    df=df,
                    model=model,
                    meta=meta,
                    patient_id=pB,
                    device_str=device,
                    risk_mode=risk_mode,
                    risk_ref=risk_ref,
                    smooth_plot=smooth_plot,
                    cohort_median_pfs=cohort_median_pfs,
                    cohort_median_os=cohort_median_os,
                )

            st.markdown("### Key differences (top deltas)")
            delta_keys = [k for k in [
                "tmb_proxy", "CD274_expr", "immune_score", "proliferation_score", "hypoxia_score", "emt_score",
                "tumor_volume_ml", "tumor_longest_diam_mm",
                "ajcc_pathologic_stage", "tx_had_surgery", "tx_had_radiation", "tx_had_pharma",
            ] if k in df.columns]
            deltas = compute_top_deltas(df, pA, pB, delta_keys, k=10)
            st.dataframe(deltas, use_container_width=True, hide_index=True)

            st.markdown("### Overlay curves (PFS)")
            # overlay plot for quick visual comparison (PFS only; keeps legend manageable)
            fig = plt.figure(figsize=(7.6, 4.4), dpi=140)
            ax = fig.add_subplot(111)
            for pid in [pA, pB]:
                row = df[df["patient_id"] == pid].iloc[0]
                pred = predict_patient_curves(model, meta, row, device_str=device, smooth_plot=smooth_plot)
                ax.plot(pred["t_pfs"], pred["S_pfs_plot"], linewidth=2.0, label=f"{pid} (med={int(pred['pred_median_pfs'])}d)")
                # observed line
                obs = row.get("pfi_days", np.nan)
                if pd.notna(obs):
                    ax.axvline(float(obs), linestyle=":", linewidth=1.0, alpha=0.7)

            if np.isfinite(cohort_median_pfs):
                ax.axvline(float(cohort_median_pfs), linestyle="--", linewidth=1.0, alpha=0.55, label="Cohort median (obs)")
            ax.set_title("PFS survival forecast (overlay)")
            ax.set_xlabel("Time (days)")
            ax.set_ylabel("Survival probability")
            ax.set_ylim(0.0, 1.02)
            ax.grid(True, alpha=0.25)
            ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)

    # Debug info (optional)
    with st.expander("Debug (checkpoint/model keys)"):
        st.write("Checkpoint keys:", list(meta["ckpt"].keys()))
        st.write("Model load missing keys:", meta.get("missing_keys"))
        st.write("Model load unexpected keys:", meta.get("unexpected_keys"))


if __name__ == "__main__":
    main()