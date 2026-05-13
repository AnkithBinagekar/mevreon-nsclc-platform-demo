#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mevreon NSCLC Stage-2 Demo — Multimodal Fusion → PFS/OS Forecast (Streamlit)

This app is intentionally checkpoint-driven and does NOT modify training artifacts.
It loads:
  - Feature CSV: data_out/luad_features_with_imaging.csv
  - Checkpoint: models/fno_survival_stage2_pfs_os.pt

Important: The safest way to instantiate the exact model architecture is to import
Stage2SurvivalModel from the *same* training script used to create the checkpoint
(e.g., scripts/07_train_fno_survival_stage2.py). This avoids NeuralOP/FNO API drift
and shape mismatches.
"""
from __future__ import annotations

import os
import re
import math
import inspect
import importlib.util
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import pandas as pd
import torch
import streamlit as st
import matplotlib.pyplot as plt


# -----------------------------
# Page
# -----------------------------
st.set_page_config(page_title="Mevreon NSCLC Stage-2 Demo", layout="wide")

CSS = r"""
<style>
/* overall */
.block-container { padding-top: 1.0rem; padding-bottom: 2rem; }

/* headings */
h1 { margin-bottom: 0.2rem; }
.small-muted { color: rgba(255,255,255,0.70); font-size: 0.95rem; }

/* cards */
.card {
  border: 1px solid rgba(255,255,255,0.10);
  background: rgba(255,255,255,0.03);
  padding: 14px 16px;
  border-radius: 14px;
  margin-bottom: 12px;
}
.card h3 { margin: 0 0 6px 0; font-size: 1.15rem; }
.card .kpi { font-size: 1.8rem; font-weight: 650; line-height: 1.1; }
.card .sub { color: rgba(255,255,255,0.70); font-size: 0.85rem; margin-top: 2px; }

/* badges */
.badge {
  display: inline-block;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.85rem;
  margin-left: 8px;
  border: 1px solid rgba(255,255,255,0.12);
  background: rgba(255,255,255,0.06);
}
.badge-good { background: rgba(46, 204, 113, 0.20); border-color: rgba(46,204,113,0.35); }
.badge-bad  { background: rgba(231, 76, 60, 0.20); border-color: rgba(231,76,60,0.35); }
.badge-warn { background: rgba(241, 196, 15, 0.18); border-color: rgba(241,196,15,0.35); }
.badge-info { background: rgba(52, 152, 219, 0.18); border-color: rgba(52,152,219,0.35); }

/* evidence pills */
.pill {
  display: inline-block;
  padding: 6px 10px;
  border-radius: 10px;
  background: rgba(255,255,255,0.04);
  border: 1px solid rgba(255,255,255,0.10);
  margin: 4px 6px 0 0;
  font-size: 0.90rem;
}

/* tighten sidebar radio */
div[data-testid="stSidebar"] .stRadio > div { gap: 0.25rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# -----------------------------
# Utilities
# -----------------------------
EPS = 1e-8


def _safe_torch_load(path: str, map_location: str = "cpu") -> Any:
    """
    Torch 2.6 changed default weights_only to True. We explicitly set weights_only=False
    because these checkpoints are created locally for the demo.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=False)  # torch>=2.6
    except TypeError:
        return torch.load(path, map_location=map_location)  # older torch


def _import_training_module(train_py: Path):
    spec = importlib.util.spec_from_file_location("stage2_train_module", str(train_py))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import training script at: {train_py}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _find_model_class(mod) -> type:
    # Prefer explicit name
    for name in ["Stage2SurvivalModel", "SurvivalModel", "Stage2Model"]:
        if hasattr(mod, name):
            return getattr(mod, name)
    # Fallback: find a torch.nn.Module subclass with "Survival" in its name
    for name, obj in mod.__dict__.items():
        try:
            if isinstance(obj, type) and issubclass(obj, torch.nn.Module) and "surviv" in name.lower():
                return obj
        except Exception:
            pass
    raise ImportError("Could not find a model class (expected Stage2SurvivalModel) in the training script.")


def _coerce_float(x) -> Optional[float]:
    try:
        if pd.isna(x):
            return None
        return float(x)
    except Exception:
        return None


def _col_first(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _format_days(d: Optional[float]) -> str:
    if d is None or (isinstance(d, float) and (math.isnan(d) or math.isinf(d))):
        return "—"
    if d >= 3650:
        return f"{int(round(d))} d"
    return f"{int(round(d))} d"


def _median_time_from_survival(t: np.ndarray, S: np.ndarray) -> float:
    # First time where S <= 0.5
    idx = np.where(S <= 0.5)[0]
    if len(idx) == 0:
        return float(t[-1])
    return float(t[int(idx[0])])


def _survival_from_hazard(h: np.ndarray, tmax: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert (per-step) hazard to survival S(t)=exp(-∫h dt) using a simple Riemann sum.
    """
    h = np.asarray(h, dtype=np.float64)
    h = np.clip(h, EPS, None)
    T = len(h)
    dt = 1.0 / T
    H = np.cumsum(h) * dt
    S = np.exp(-H)
    t = np.linspace(0.0, float(tmax), T)
    return t, S


def _apply_hazard_link(raw: np.ndarray) -> np.ndarray:
    """
    Heuristic: if raw contains negatives, likely logits -> sigmoid.
    If raw is already non-negative but very large, softplus stabilizes.
    """
    raw = np.asarray(raw, dtype=np.float64)
    if np.nanmin(raw) < 0.0:
        # logits
        out = 1.0 / (1.0 + np.exp(-raw))
        return np.clip(out, EPS, 1.0 - EPS)
    if np.nanmax(raw) > 5.0:
        out = np.log1p(np.exp(raw))  # softplus
        return np.clip(out, EPS, None)
    # already usable
    return np.clip(raw, EPS, None)


def _badge_class(kind: str) -> str:
    return {
        "good": "badge badge-good",
        "bad": "badge badge-bad",
        "warn": "badge badge-warn",
        "info": "badge badge-info",
    }.get(kind, "badge")


def _hi_lo_badge(value: Optional[float], thr: Optional[float], higher_is_worse: bool = True) -> Tuple[str, str]:
    """
    Returns (label, css_kind) for a badge based on threshold.
    """
    if value is None or thr is None:
        return ("N/A", "info")
    high = value >= thr
    if higher_is_worse:
        return ("High" if high else "Low", "bad" if high else "good")
    else:
        # higher is better
        return ("High" if high else "Low", "good" if high else "bad")


def _hot_cold_badge(value: Optional[float], thr: Optional[float], higher_is_hot: bool = True) -> Tuple[str, str]:
    if value is None or thr is None:
        return ("N/A", "info")
    hot = value >= thr if higher_is_hot else value < thr
    return ("Hot" if hot else "Cold", "bad" if hot else "info")


# -----------------------------
# Load data/model
# -----------------------------
@st.cache_data(show_spinner=False)
def load_features_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "patient_id" not in df.columns:
        raise ValueError("Feature CSV must contain a 'patient_id' column.")
    return df


@st.cache_resource(show_spinner=False)
def load_stage2_model_and_meta(
    checkpoint_path: str,
    device_str: str,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    ckpt = _safe_torch_load(checkpoint_path, map_location="cpu")

    if not isinstance(ckpt, dict):
        raise ValueError("Checkpoint must be a dict-like object.")

    state_dict = ckpt.get("state_dict") or ckpt.get("model_state_dict")
    if state_dict is None:
        raise KeyError("Checkpoint missing 'state_dict' (or 'model_state_dict').")

    # torch sometimes injects metadata keys into the saved dict
    if isinstance(state_dict, dict) and "_metadata" in state_dict:
        state_dict = {k: v for k, v in state_dict.items() if k != "_metadata"}

    feature_cols = ckpt.get("feature_cols")
    if feature_cols is None:
        raise KeyError("Checkpoint missing 'feature_cols' (needed to align input vector).")

    mu = np.asarray(ckpt.get("mu"), dtype=np.float64)
    sd = np.asarray(ckpt.get("sd"), dtype=np.float64)
    if mu.size == 0 or sd.size == 0:
        raise KeyError("Checkpoint missing 'mu'/'sd' (feature scaler statistics).")
    sd = np.where(sd == 0.0, 1.0, sd)

    t_steps = int(ckpt.get("t_steps", 256))
    tmax_pfs = float(ckpt.get("tmax_pfs", 2000.0))
    tmax_os = float(ckpt.get("tmax_os", 3000.0))

    # Import model class from training script to ensure architecture matches checkpoint
    root = Path(__file__).resolve().parent
    train_py = root / "scripts" / "07_train_fno_survival_stage2.py"
    if not train_py.exists():
        raise FileNotFoundError(
            f"Expected training script at {train_py}. "
            "Please keep scripts/07_train_fno_survival_stage2.py alongside the app."
        )

    mod = _import_training_module(train_py)
    ModelClass = _find_model_class(mod)

    # Instantiate: try common constructor shapes
    model = None
    last_err = None
    for kwargs in [
        dict(n_features=len(feature_cols), t_steps=t_steps),
        dict(n_features=len(feature_cols), t_steps=t_steps, tmax_pfs=tmax_pfs, tmax_os=tmax_os),
        dict(n_features=len(feature_cols)),
        dict(),
    ]:
        try:
            model = ModelClass(**kwargs)
            break
        except Exception as e:
            last_err = e
            model = None

    if model is None:
        raise RuntimeError(f"Could not instantiate model class {ModelClass.__name__}: {last_err}")

    device = torch.device(device_str)
    model.to(device)
    # Load weights (strict=False is safer across minor key mismatches)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    # A few unexpected keys can exist across torch/neuralop versions; we tolerate but surface in UI.
    meta = dict(
        feature_cols=list(feature_cols),
        mu=mu,
        sd=sd,
        t_steps=t_steps,
        tmax_pfs=tmax_pfs,
        tmax_os=tmax_os,
        missing_keys=missing,
        unexpected_keys=unexpected,
    )
    model.eval()
    return model, meta


@torch.no_grad()
def predict_patient_curves(
    model: torch.nn.Module,
    meta: Dict[str, Any],
    row: pd.Series,
    device_str: str,
) -> Dict[str, Any]:
    feature_cols = meta["feature_cols"]
    mu = meta["mu"]
    sd = meta["sd"]
    t_steps = int(meta["t_steps"])
    tmax_pfs = float(meta["tmax_pfs"])
    tmax_os = float(meta["tmax_os"])

    x = row.reindex(feature_cols).astype(float).values
    x = (x - mu) / sd
    x_t = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(device_str)  # [1, F]

    out = model(x_t)

    # Normalize outputs to hazards for PFS/OS
    h_pfs = None
    h_os = None

    if isinstance(out, (tuple, list)) and len(out) >= 2:
        h_pfs, h_os = out[0], out[1]
    elif isinstance(out, dict):
        # common keys
        for k in ["h_pfs", "hazard_pfs", "pfs", "haz_pfs"]:
            if k in out:
                h_pfs = out[k]
                break
        for k in ["h_os", "hazard_os", "os", "haz_os"]:
            if k in out:
                h_os = out[k]
                break
        if h_pfs is None and "hazard" in out:
            hz = out["hazard"]
            if torch.is_tensor(hz) and hz.ndim == 3 and hz.shape[-1] >= 2:
                h_pfs = hz[..., 0]
                h_os = hz[..., 1]
    elif torch.is_tensor(out):
        if out.ndim == 3:
            # [B, T, C] or [B, C, T]
            if out.shape[-1] == 2:
                h_pfs = out[..., 0]
                h_os = out[..., 1]
            elif out.shape[1] == 2:
                h_pfs = out[:, 0, :]
                h_os = out[:, 1, :]
            else:
                # single head
                h_pfs = out.squeeze(0)
        elif out.ndim == 2 and out.shape[1] == t_steps * 2:
            out2 = out.view(1, t_steps, 2)
            h_pfs = out2[..., 0]
            h_os = out2[..., 1]
        else:
            h_pfs = out

    if h_pfs is None:
        raise RuntimeError("Model forward() did not return a recognizable hazard output.")

    h_pfs = h_pfs.squeeze().detach().cpu().numpy()
    if h_pfs.ndim != 1:
        h_pfs = np.ravel(h_pfs)
    if len(h_pfs) != t_steps:
        # tolerate off-by-one
        h_pfs = h_pfs[:t_steps]

    if h_os is not None:
        h_os = h_os.squeeze().detach().cpu().numpy()
        if h_os.ndim != 1:
            h_os = np.ravel(h_os)
        if len(h_os) != t_steps:
            h_os = h_os[:t_steps]

    h_pfs = _apply_hazard_link(h_pfs)
    t_pfs, S_pfs = _survival_from_hazard(h_pfs, tmax=tmax_pfs)

    out_dict = dict(
        t_pfs=t_pfs,
        S_pfs=S_pfs,
        pred_median_pfs=_median_time_from_survival(t_pfs, S_pfs),
        h_pfs=h_pfs,
    )

    if h_os is not None:
        h_os = _apply_hazard_link(h_os)
        t_os, S_os = _survival_from_hazard(h_os, tmax=tmax_os)
        out_dict.update(
            t_os=t_os,
            S_os=S_os,
            pred_median_os=_median_time_from_survival(t_os, S_os),
            h_os=h_os,
        )

    # Observed outcomes if present
    out_dict["obs_pfs_days"] = _coerce_float(row.get("pfi_days"))
    out_dict["obs_pfs_event"] = int(row.get("pfi_event")) if "pfi_event" in row else None
    out_dict["obs_os_days"] = _coerce_float(row.get("os_days"))
    out_dict["obs_os_event"] = int(row.get("os_event")) if "os_event" in row else None

    return out_dict


def _risk_label_from_profile(pred: Dict[str, Any], mode: str) -> Tuple[str, str]:
    """
    mode:
      - "Absolute (PFS@12mo)": high if S_pfs(365) < 0.5
      - "Absolute (PFS@6mo)": high if S_pfs(180) < 0.5
      - "Median (PFS<12mo)": high if pred_median_pfs < 365
      - "Relative (vs cohort median)": handled outside (needs cohort median)
    """
    t = pred["t_pfs"]
    S = pred["S_pfs"]
    if mode == "Absolute (PFS@6mo)":
        horizon = 180.0
        s = float(np.interp(horizon, t, S))
        return ("High-risk" if s < 0.5 else "Low-risk", "bad" if s < 0.5 else "good")
    if mode == "Median (PFS<12mo)":
        m = float(pred["pred_median_pfs"])
        return ("High-risk" if m < 365.0 else "Low-risk", "bad" if m < 365.0 else "good")
    # default Absolute (PFS@12mo)
    horizon = 365.0
    s = float(np.interp(horizon, t, S))
    return ("High-risk" if s < 0.5 else "Low-risk", "bad" if s < 0.5 else "good")


def _build_patient_card_fields(df: pd.DataFrame, row: pd.Series) -> Dict[str, str]:
    age_c = _col_first(df, ["age_at_index", "age_at_diagnosis", "age", "age_years"])
    sex_c = _col_first(df, ["gender", "sex"])
    stage_c = _col_first(df, ["ajcc_pathologic_stage", "tumor_stage", "clinical_stage"])

    age = _coerce_float(row.get(age_c)) if age_c else None
    sex = str(row.get(sex_c)) if sex_c and not pd.isna(row.get(sex_c)) else "Not listed"
    stage = str(row.get(stage_c)) if stage_c and not pd.isna(row.get(stage_c)) else "Not listed"

    # Treatments (from parsed clinical case + derived flags)
    had_surg = int(row.get("tx_had_surgery", 0)) if "tx_had_surgery" in row else 0
    had_rad = int(row.get("tx_had_radiation", 0)) if "tx_had_radiation" in row else 0
    had_pharma = int(row.get("tx_had_pharma", 0)) if "tx_had_pharma" in row else 0

    tx = []
    if had_surg: tx.append("Surgery")
    if had_pharma: tx.append("Systemic")
    if had_rad: tx.append("Radiation")
    tx_str = ", ".join(tx) if tx else "Not listed"

    return {
        "Age": f"{int(round(age))}" if age is not None else "Not listed",
        "Sex": sex,
        "Stage": stage,
        "Treatments": tx_str,
    }


def _molecular_badges(df: pd.DataFrame, row: pd.Series) -> Dict[str, Tuple[str, str, str]]:
    """
    Returns dict of label -> (display_value, badge_text, css_kind)
    """
    # cohort thresholds for "High/Low" badges
    def thr(col: str) -> Optional[float]:
        if col not in df.columns:
            return None
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.notna().sum() < 2:
            return None
        return float(vals.median())

    out = {}

    # TMB
    tmb_col = _col_first(df, ["tmb_mut_mb", "tmb_proxy_mut_per_mb"])
    tmb_val = _coerce_float(row.get(tmb_col)) if tmb_col else None
    tmb_thr = thr(tmb_col) if tmb_col else None
    tmb_badge, tmb_kind = _hi_lo_badge(tmb_val, tmb_thr, higher_is_worse=True)
    out["TMB"] = (f"{tmb_val:.2f} mut/Mb" if tmb_val is not None else "—", tmb_badge, tmb_kind)

    # PD-L1 (CD274 expression)
    pdl1_col = _col_first(df, ["CD274_expr", "PDL1_expr", "PD_L1_expr"])
    pdl1_val = _coerce_float(row.get(pdl1_col)) if pdl1_col else None
    pdl1_thr = thr(pdl1_col) if pdl1_col else None
    pdl1_badge, pdl1_kind = _hi_lo_badge(pdl1_val, pdl1_thr, higher_is_worse=False)  # higher is "better immune marker"
    out["PD-L1 (CD274)"] = (f"{pdl1_val:.2f} (TPM/expr)" if pdl1_val is not None else "—", pdl1_badge, pdl1_kind)

    # Immune / Proliferation / Hypoxia / EMT signatures
    sig_map = [
        ("Immune", "sig_immune", False, _hot_cold_badge),
        ("Proliferation", "sig_proliferation", True, _hi_lo_badge),
        ("Hypoxia", "sig_hypoxia", True, _hi_lo_badge),
        ("EMT/Invasion", "sig_emt_invasion", True, _hi_lo_badge),
    ]
    for label, col, higher_is_worse, fn in sig_map:
        if col not in df.columns:
            continue
        val = _coerce_float(row.get(col))
        th = thr(col)
        if fn is _hot_cold_badge:
            badge, kind = fn(val, th, higher_is_hot=True)
        else:
            badge, kind = fn(val, th, higher_is_worse=higher_is_worse)
        out[label] = (f"{val:.2f}" if val is not None else "—", badge, kind)

    # Key mutations
    key_mut_cols = [c for c in df.columns if c.startswith("mut_")]
    key_hits = [c.replace("mut_", "") for c in key_mut_cols if int(row.get(c, 0) or 0) == 1]
    if key_hits:
        out["Key mutation(s)"] = (", ".join(key_hits[:4]) + ("…" if len(key_hits) > 4 else ""), "Detected", "warn")
    else:
        out["Key mutation(s)"] = ("None", "None", "info")

    return out


def _risk_assessment_bullets(df: pd.DataFrame, row: pd.Series, pred: Dict[str, Any], risk_mode: str) -> List[str]:
    bullets = []
    badges = _molecular_badges(df, row)

    # Use badges + imaging for explanations
    tmb_text = badges.get("TMB", ("—", "N/A", "info"))[1]
    pdl1_text = badges.get("PD-L1 (CD274)", ("—", "N/A", "info"))[1]
    immune_text = badges.get("Immune", ("—", "N/A", "info"))[1]
    hyp_text = badges.get("Hypoxia", ("—", "N/A", "info"))[1]
    prol_text = badges.get("Proliferation", ("—", "N/A", "info"))[1]

    # Tumor burden
    tv = _coerce_float(row.get("tumor_volume_ml")) if "tumor_volume_ml" in row else None
    if tv is not None:
        tv_thr = float(pd.to_numeric(df["tumor_volume_ml"], errors="coerce").median()) if "tumor_volume_ml" in df.columns else None
        if tv_thr is not None:
            if tv >= tv_thr:
                bullets.append(f"High tumor burden (tumor_volume_ml {tv:.1f} ≥ cohort median {tv_thr:.1f}).")
            else:
                bullets.append(f"Lower tumor burden (tumor_volume_ml {tv:.1f} < cohort median {tv_thr:.1f}).")

    # Molecular drivers
    if tmb_text in ("High",) and pdl1_text in ("High",):
        bullets.append("Immunogenic profile: high TMB + high PD-L1 (may correlate with IO sensitivity).")
    elif tmb_text in ("Low",) and pdl1_text in ("Low",):
        bullets.append("Lower immunogenic profile: low TMB + low PD-L1 (may correlate with IO resistance).")

    if immune_text in ("Hot",):
        bullets.append("Immune-hot signature (immune activation features elevated).")
    else:
        bullets.append("Immune-cold signature (immune activation features less prominent).")

    if prol_text == "High":
        bullets.append("High proliferation signature (associated with aggressive growth biology).")
    if hyp_text == "High":
        bullets.append("High hypoxia signature (associated with radio/chemo resistance and aggressiveness).")

    # Treatments (presence flags)
    tx = []
    if int(row.get("tx_had_pharma", 0) or 0) == 1:
        tx.append("systemic")
    if int(row.get("tx_had_radiation", 0) or 0) == 1:
        tx.append("radiation")
    if int(row.get("tx_had_surgery", 0) or 0) == 1:
        tx.append("surgery")
    if tx:
        bullets.append(f"Observed treatment exposure flags: {', '.join(tx)}.")

    # Anchor to risk mode
    if risk_mode.startswith("Absolute"):
        bullets.append("Risk band is computed from the patient’s predicted PFS survival probability at a fixed horizon (no cohort comparison).")
    else:
        bullets.append("Risk band is computed from a patient-specific predicted median time threshold (no cohort comparison).")

    # limit
    return bullets[:5]


def _plot_single_survival(
    t: np.ndarray,
    S: np.ndarray,
    pred_median: float,
    obs_days: Optional[float],
    obs_event: Optional[int],
    title: str,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.plot(t, S, label="Predicted survival S(t)")
    ax.axvline(pred_median, linestyle="--", linewidth=1.5, label=f"Pred median ({int(round(pred_median))}d)")
    if obs_days is not None:
        ax.axvline(obs_days, linestyle=":", linewidth=1.5, label=f"Observed ({int(round(obs_days))}d)")
        # marker at observed time
        y = float(np.interp(obs_days, t, S))
        if obs_event is None:
            ax.scatter([obs_days], [y], s=50, marker="o")
        elif int(obs_event) == 1:
            ax.scatter([obs_days], [y], s=55, marker="o")
        else:
            ax.scatter([obs_days], [y], s=55, marker="^")

    ax.set_title(title)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()
    return fig


def _render_patient_panel(
    df: pd.DataFrame,
    model: torch.nn.Module,
    meta: Dict[str, Any],
    patient_id: str,
    device_str: str,
    risk_mode: str,
):
    row = df[df["patient_id"] == patient_id].iloc[0]
    split = str(row.get("split", "—")) if "split" in row else "—"

    pred = predict_patient_curves(model, meta, row, device_str=device_str)

    risk_text, risk_kind = _risk_label_from_profile(pred, risk_mode)
    hdr_fields = _build_patient_card_fields(df, row)
    badges = _molecular_badges(df, row)
    bullets = _risk_assessment_bullets(df, row, pred, risk_mode)

    # Header
    st.markdown(
        f"<div class='card'><h3>Patient <b>{patient_id}</b> · {split} · "
        f"<span class='{_badge_class(risk_kind)}'>{risk_text}</span></h3>"
        f"<div class='small-muted'>Demographics and treatment at-a-glance</div>"
        f"<div style='margin-top:10px;'>"
        f"<span class='pill'><b>Age</b>: {hdr_fields['Age']}</span>"
        f"<span class='pill'><b>Sex</b>: {hdr_fields['Sex']}</span>"
        f"<span class='pill'><b>Stage</b>: {hdr_fields['Stage']}</span>"
        f"<span class='pill'><b>Treatments</b>: {hdr_fields['Treatments']}</span>"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    # KPI row
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"<div class='card'><div class='sub'>Pred median PFS</div>"
            f"<div class='kpi'>{_format_days(pred.get('pred_median_pfs'))}</div></div>",
            unsafe_allow_html=True,
        )
    with c2:
        if "pred_median_os" in pred:
            st.markdown(
                f"<div class='card'><div class='sub'>Pred median OS</div>"
                f"<div class='kpi'>{_format_days(pred.get('pred_median_os'))}</div></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='card'><div class='sub'>Pred median OS</div><div class='kpi'>—</div></div>",
                unsafe_allow_html=True,
            )
    with c3:
        obs_pfs = pred.get("obs_pfs_days")
        obs_os = pred.get("obs_os_days")
        st.markdown(
            f"<div class='card'><div class='sub'>Observed PFS / OS</div>"
            f"<div class='kpi'>{_format_days(obs_pfs)} / {_format_days(obs_os)}</div></div>",
            unsafe_allow_html=True,
        )

    # Molecular panel + Risk box
    left, right = st.columns([1.1, 0.9])
    with left:
        st.markdown("<div class='card'><h3>Molecular & Expression</h3>", unsafe_allow_html=True)
        for label, (val, badge_text, kind) in badges.items():
            st.markdown(
                f"<div style='margin: 6px 0;'><b>{label}</b>: {val}"
                f"<span class='{_badge_class(kind)}'>{badge_text}</span></div>",
                unsafe_allow_html=True,
            )
        st.markdown("<div class='small-muted' style='margin-top:8px;'>Badges are shown relative to cohort medians (for interpretability).</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='card'><h3>Risk Assessment</h3>", unsafe_allow_html=True)
        for b in bullets:
            st.markdown(f"- {b}")
        st.markdown("<div class='small-muted'>Decision-support signal only (not a clinical decision).</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Forecast curves (tabs)
    st.markdown("<div class='card'><h3>Forecast curves</h3></div>", unsafe_allow_html=True)
    tab_pfs, tab_os = st.tabs(["PFS", "OS"])
    with tab_pfs:
        fig = _plot_single_survival(
            pred["t_pfs"],
            pred["S_pfs"],
            pred["pred_median_pfs"],
            pred.get("obs_pfs_days"),
            pred.get("obs_pfs_event"),
            "PFS Survival Forecast (predicted) with Observed Marker",
        )
        st.pyplot(fig, use_container_width=True)
        st.markdown("<div class='small-muted'>Dashed line = predicted median. Dotted line/marker = observed time (circle=event, triangle=censored).</div>", unsafe_allow_html=True)
    with tab_os:
        if "t_os" not in pred:
            st.info("OS head was not found in this checkpoint/model output. (PFS only.)")
        else:
            fig = _plot_single_survival(
                pred["t_os"],
                pred["S_os"],
                pred["pred_median_os"],
                pred.get("obs_os_days"),
                pred.get("obs_os_event"),
                "OS Survival Forecast (predicted) with Observed Marker",
            )
            st.pyplot(fig, use_container_width=True)
            st.markdown("<div class='small-muted'>Dashed line = predicted median. Dotted line/marker = observed time (circle=event, triangle=censored).</div>", unsafe_allow_html=True)

    # Evidence tabs
    st.markdown("<div class='card'><h3>Evidence tabs</h3><div class='small-muted'>Surface the inputs that drive the forecast.</div></div>", unsafe_allow_html=True)
    tabs = st.tabs(["Imaging", "RNA + signatures", "Mutations + TMB", "Clinical", "Biospecimen", "Treatment", "Raw profile"])

    with tabs[0]:
        imaging_cols = [c for c in df.columns if c.startswith("rad_") or c in ["tumor_volume_ml", "tumor_longest_diam_mm", "tumor_grade"]]
        if imaging_cols:
            st.dataframe(pd.DataFrame({"feature": imaging_cols, "value": [row.get(c) for c in imaging_cols]}), use_container_width=True, hide_index=True)
        else:
            st.info("No imaging-derived features found.")

    with tabs[1]:
        rna_cols = [c for c in df.columns if c.endswith("_expr") and not c.startswith("mut_")]
        sig_cols = [c for c in df.columns if c.startswith("sig_")]
        cols2 = rna_cols[:20] + sig_cols
        if cols2:
            st.dataframe(pd.DataFrame({"feature": cols2, "value": [row.get(c) for c in cols2]}), use_container_width=True, hide_index=True)
        else:
            st.info("No RNA/signature columns found.")

    with tabs[2]:
        mut_cols = [c for c in df.columns if c.startswith("mut_")]
        tmb_cols = [c for c in df.columns if "tmb" in c.lower()]
        cols2 = tmb_cols + mut_cols
        if cols2:
            st.dataframe(pd.DataFrame({"feature": cols2, "value": [row.get(c) for c in cols2]}), use_container_width=True, hide_index=True)
        else:
            st.info("No mutation/TMB columns found.")

    with tabs[3]:
        clinical_cols = [c for c in df.columns if c.startswith("clinical_")] + [c for c in ["age_at_index","gender","ajcc_pathologic_stage","race","ethnicity","cigarettes_per_day","days_to_last_follow_up","days_to_death","vital_status"] if c in df.columns]
        clinical_cols = list(dict.fromkeys(clinical_cols))
        if clinical_cols:
            st.dataframe(pd.DataFrame({"feature": clinical_cols, "value": [row.get(c) for c in clinical_cols]}), use_container_width=True, hide_index=True)
        else:
            st.info("No clinical columns found.")

    with tabs[4]:
        bio_cols = [c for c in df.columns if c.startswith("bio_")] + [c for c in ["sample_count","aliquot_count"] if c in df.columns]
        bio_cols = list(dict.fromkeys(bio_cols))
        if bio_cols:
            st.dataframe(pd.DataFrame({"feature": bio_cols, "value": [row.get(c) for c in bio_cols]}), use_container_width=True, hide_index=True)
        else:
            st.info("No biospecimen columns found.")

    with tabs[5]:
        tx_cols = [c for c in df.columns if c.startswith("tx_")]
        if tx_cols:
            st.dataframe(pd.DataFrame({"feature": tx_cols, "value": [row.get(c) for c in tx_cols]}), use_container_width=True, hide_index=True)
        else:
            st.info("No treatment-derived columns found.")

    with tabs[6]:
        # Raw row (transpose, small)
        st.dataframe(pd.DataFrame({"feature": df.columns, "value": [row.get(c) for c in df.columns]}), use_container_width=True, hide_index=True)


# -----------------------------
# Main UI
# -----------------------------
def main():
    st.title("Mevreon NSCLC Stage-2 Demo — Multimodal Fusion → PFS/OS Forecast")
    st.markdown(
        "<div class='small-muted'>Prototype on TCGA-LUAD-style inputs. The value is end-to-end fusion "
        "(imaging + RNA + mutations + clinical/biospecimen) and survival forecasting with evidence surfaced alongside the curves.</div>",
        unsafe_allow_html=True,
    )

    # Sidebar
    st.sidebar.header("Data / Model")

    default_csv = "data_out/luad_features_with_imaging.csv"
    default_ckpt = "models/fno_survival_stage2_pfs_os.pt"

    csv_path = st.sidebar.text_input("Features CSV", value=default_csv)
    ckpt_path = st.sidebar.text_input("Model checkpoint", value=default_ckpt)

    device = st.sidebar.selectbox("Device", options=["cpu", "cuda"], index=0)
    risk_mode = st.sidebar.selectbox(
        "Risk mode",
        options=["Absolute (PFS@12mo)", "Absolute (PFS@6mo)", "Median (PFS<12mo)"],
        index=0,
        help="Risk is computed from the patient’s predicted curve (patient-profile based), not by comparing to cohort.",
    )

    st.sidebar.divider()
    st.sidebar.header("Patient selection")
    mode = st.sidebar.radio("Mode", options=["Single patient", "Compare patients"], index=0)

    try:
        df = load_features_csv(csv_path)
    except Exception as e:
        st.error(f"Failed to load Feature CSV: {e}")
        return

    # Basic patient table in sidebar
    view_cols = ["patient_id"]
    for c in ["split", "pfi_days", "pfi_event", "os_days", "os_event"]:
        if c in df.columns:
            view_cols.append(c)

    st.sidebar.caption("Patients (from feature CSV)")
    st.sidebar.dataframe(df[view_cols], height=190, use_container_width=True, hide_index=True)

    # Load model once
    try:
        model, meta = load_stage2_model_and_meta(ckpt_path, device_str=device)
    except Exception as e:
        st.error(f"Failed to load model/checkpoint: {e}")
        st.stop()

    # Surface model loading warnings without breaking UI
    if meta.get("unexpected_keys"):
        with st.expander("Model load notes (unexpected keys)"):
            st.write(meta["unexpected_keys"])
    if meta.get("missing_keys"):
        with st.expander("Model load notes (missing keys)"):
            st.write(meta["missing_keys"])

    # Patient selector
    patient_ids = df["patient_id"].astype(str).tolist()

    search = st.sidebar.text_input("Search patient_id (contains)", value="")
    if search.strip():
        patient_ids_filtered = [pid for pid in patient_ids if search.strip().lower() in pid.lower()]
    else:
        patient_ids_filtered = patient_ids

    if mode == "Single patient":
        sel = st.sidebar.selectbox("Choose a patient", options=patient_ids_filtered)
        st.subheader("Single patient view")
        _render_patient_panel(df, model, meta, sel, device_str=device, risk_mode=risk_mode)

    else:
        st.subheader("Compare patients")
        sel = st.sidebar.multiselect("Select up to 4 patients", options=patient_ids_filtered, default=patient_ids_filtered[:2])
        sel = sel[:4]

        if len(sel) == 0:
            st.info("Select at least one patient to compare.")
            return

        # Two-column panels (each panel uses same layout components)
        for i in range(0, len(sel), 2):
            cols = st.columns(2)
            for j in range(2):
                idx = i + j
                if idx >= len(sel):
                    break
                with cols[j]:
                    _render_patient_panel(df, model, meta, sel[idx], device_str=device, risk_mode=risk_mode)

        # Optional: a compact differences view (top deltas)
        st.markdown("### Differences (top deltas across selected patients)")
        cand = ["tmb_mut_mb", "CD274_expr", "sig_immune", "sig_proliferation", "sig_hypoxia", "tumor_volume_ml",
                "tx_had_pharma", "tx_had_radiation", "tx_had_surgery", "age_at_index"]
        cand = [c for c in cand if c in df.columns]
        if cand:
            comp = df[df["patient_id"].isin(sel)][["patient_id"] + cand].copy()
            st.dataframe(comp, use_container_width=True, hide_index=True)
        else:
            st.info("No common comparison columns found in this dataset.")


if __name__ == "__main__":
    main()
