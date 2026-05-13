# app_stage2_plus_v4.py
# Mevreon NSCLC Stage-2 Demo — Multimodal Fusion → PFS/OS Forecast
# - Works with existing training artifacts (no retraining required)
# - Checkpoint: models/fno_survival_stage2_pfs_os.pt
# - Feature CSV: data_out/luad_features_with_imaging.csv
#
# Launch:
#   streamlit run app_stage2_plus_v4.py
#
# Notes:
# - This demo forecasts a *survival distribution* S(t) (probability of remaining progression-free / alive).
# - The "Pred median" is the time where S(t) crosses 0.5 (a standard survival summary).
# - The "Observed PFS/OS" is the single outcome time recorded in TCGA-CDR; it is not a median.

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import streamlit as st
import matplotlib.pyplot as plt

# neuralop is used by your training pipeline
from neuralop.models import FNO


# ----------------------------
# Configuration (paths)
# ----------------------------
DEFAULT_DATA_CSV = "data_out/luad_features_with_imaging.csv"
DEFAULT_CKPT = "models/fno_survival_stage2_pfs_os.pt"


# ----------------------------
# Utilities
# ----------------------------
def _first_present(d: pd.Series, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in d.index:
            return c
    return None


def _coerce_float(x, default=np.nan):
    try:
        if x is None:
            return default
        if isinstance(x, str) and x.strip() == "":
            return default
        return float(x)
    except Exception:
        return default


def _safe_lower(x) -> str:
    return str(x).strip().lower()


def _extract_int(s: str, default: int = 0) -> int:
    m = re.search(r"(\d+)", s)
    return int(m.group(1)) if m else default


def _count_indexed(prefix: str, keys: List[str]) -> int:
    # Count unique integer indices after a prefix like 'fno.fno_blocks.convs.'
    idxs = set()
    for k in keys:
        if k.startswith(prefix):
            rest = k[len(prefix):]
            idxs.add(_extract_int(rest, default=-1))
    return (max(idxs) + 1) if idxs else 0


def _smooth_curve(t: np.ndarray, y: np.ndarray, dense: int = 800) -> Tuple[np.ndarray, np.ndarray]:
    # Lightweight "smooth" display via interpolation to a dense grid.
    dense = max(dense, int(len(t) * 10))
    t2 = np.linspace(float(t.min()), float(t.max()), dense)
    y2 = np.interp(t2, t, y)
    return t2, y2


# ----------------------------
# Model definition (matches checkpoint keys)
# ----------------------------
class Stage2SurvivalModel(nn.Module):
    """
    Reconstructs the architecture used by 07_train_fno_survival_stage2.py from the checkpoint weights.

    The checkpoint state_dict indicates two submodules:
      - encoder.* (an MLP that maps feature vector → context embedding)
      - fno.*     (a 1D FNO over time that maps [context (+time)] → hazard sequence(s))
    """

    def __init__(self, n_features: int, enc_h1: int, enc_h2: int, context_dim: int,
                 fno_in_channels: int, fno_hidden_channels: int, fno_out_channels: int,
                 fno_n_modes: List[int], fno_n_layers: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, enc_h1),
            nn.GELU(),
            nn.Dropout(p=0.0),
            nn.Linear(enc_h1, enc_h2),
            nn.GELU(),
            nn.Linear(enc_h2, context_dim),
        )
        self.fno = FNO(
            n_modes=fno_n_modes,               # must be list/tuple
            hidden_channels=fno_hidden_channels,
            in_channels=fno_in_channels,
            out_channels=fno_out_channels,
            n_layers=fno_n_layers,
        )

    def forward(self, x: torch.Tensor, t_steps: int, add_time_channel: bool = True) -> torch.Tensor:
        """
        x: [B, n_features]
        returns:
          y: [B, out_channels, T]   (hazard logits; caller applies softplus)
        """
        B = x.shape[0]
        z = self.encoder(x)  # [B, context_dim]
        z = z[:, :, None].repeat(1, 1, t_steps)  # [B, context_dim, T]

        chans: List[torch.Tensor] = [z]

        # Optionally append time coordinate (normalized 0..1) and a constant-ones channel.
        if add_time_channel:
            t = torch.linspace(0.0, 1.0, t_steps, device=x.device)[None, None, :].repeat(B, 1, 1)
            chans.append(t)

        ones = torch.ones((B, 1, t_steps), device=x.device)
        chans.append(ones)

        fno_in = torch.cat(chans, dim=1)  # [B, C, T]

        # If inferred in_channels differs, pad/truncate safely.
        C_expected = self.fno.in_channels
        C_actual = fno_in.shape[1]
        if C_actual < C_expected:
            pad = torch.zeros((B, C_expected - C_actual, t_steps), device=x.device)
            fno_in = torch.cat([fno_in, pad], dim=1)
        elif C_actual > C_expected:
            fno_in = fno_in[:, :C_expected, :]

        y = self.fno(fno_in)

        # neuralop typically returns [B, out_channels, T] for 1D, but handle [B, T, out]
        if y.ndim == 3 and y.shape[1] == t_steps:
            y = y.permute(0, 2, 1)  # [B, out, T]
        return y


# ----------------------------
# Checkpoint loading
# ----------------------------
@dataclass
class LoadedArtifacts:
    df: pd.DataFrame
    feature_cols: List[str]
    mu: np.ndarray
    sd: np.ndarray
    t_steps: int
    tmax_pfs: float
    tmax_os: float
    model: Stage2SurvivalModel
    device: torch.device


def _safe_torch_load(path: str) -> Dict:
    """
    Robust to PyTorch 2.6 weights_only default change and safe globals.
    """
    try:
        return torch.load(path, map_location="cpu")  # weights_only defaults to True in newer torch
    except Exception:
        # allowlist GELU if needed, then load with weights_only=False
        try:
            from torch.serialization import add_safe_globals
            add_safe_globals([torch._C._nn.gelu])
        except Exception:
            pass
        return torch.load(path, map_location="cpu", weights_only=False)


def _infer_model_from_state_dict(sd: Dict[str, torch.Tensor]) -> Tuple[Stage2SurvivalModel, Dict]:
    """
    Infer encoder and FNO constructor args from weight shapes.
    Returns (model, info_dict).
    """
    # ---- Encoder dims ----
    w0 = sd["encoder.0.weight"]          # [enc_h1, n_features]
    w3 = sd["encoder.3.weight"]          # [enc_h2, enc_h1]
    w5 = sd["encoder.5.weight"]          # [context_dim, enc_h2]
    enc_h1 = int(w0.shape[0])
    n_features = int(w0.shape[1])
    enc_h2 = int(w3.shape[0])
    context_dim = int(w5.shape[0])

    keys = list(sd.keys())

    # ---- FNO dims ----
    # n_layers: count spectral conv blocks
    n_layers = _count_indexed("fno.fno_blocks.convs.", keys)
    if n_layers <= 0:
        # fallback: try an alternative naming (rare)
        n_layers = 4

    # n_modes: infer from spectral weight tensor
    conv_w_keys = [k for k in keys if k.startswith("fno.fno_blocks.convs.") and k.endswith(".weight.tensor")]
    conv_w_keys.sort(key=lambda x: _extract_int(x))
    if conv_w_keys:
        n_modes_1d = int(sd[conv_w_keys[0]].shape[-1])
    else:
        n_modes_1d = 16
    n_modes = [n_modes_1d]  # neuralop expects list/tuple

    # hidden_channels: infer from conv bias
    conv_b_keys = [k for k in keys if k.startswith("fno.fno_blocks.convs.") and k.endswith(".bias")]
    conv_b_keys.sort(key=lambda x: _extract_int(x))
    if conv_b_keys:
        hidden_channels = int(sd[conv_b_keys[0]].shape[0])
    else:
        hidden_channels = 64

    # in_channels: infer from lifting (ChannelMLP) conv weight
    lift_candidates = [k for k in keys if "fno.lifting" in k and k.endswith(".weight")]
    lift_in_channels = None
    if lift_candidates:
        # choose the first 3D conv weight
        for k in sorted(lift_candidates):
            w = sd[k]
            if w.ndim == 3:  # Conv1d weight [out, in, 1]
                lift_in_channels = int(w.shape[1])
                break
    if lift_in_channels is None:
        # fallback: assume context + time + ones
        lift_in_channels = context_dim + 2

    # out_channels: infer from projection last layer
    proj_candidates = [k for k in keys if "fno.projection" in k and k.endswith(".weight")]
    out_channels = None
    if proj_candidates:
        # pick the one with smallest 'out' dimension often equals out_channels
        # projection conv is usually [out_channels, hidden, 1]
        for k in sorted(proj_candidates, reverse=True):
            w = sd[k]
            if w.ndim == 3:
                out_channels = int(w.shape[0])
                break
    if out_channels is None:
        # try biases
        proj_b = [k for k in keys if "fno.projection" in k and k.endswith(".bias")]
        if proj_b:
            out_channels = int(sd[proj_b[0]].shape[0])
    if out_channels is None:
        out_channels = 2  # typical for PFS+OS

    model = Stage2SurvivalModel(
        n_features=n_features,
        enc_h1=enc_h1,
        enc_h2=enc_h2,
        context_dim=context_dim,
        fno_in_channels=lift_in_channels,
        fno_hidden_channels=hidden_channels,
        fno_out_channels=out_channels,
        fno_n_modes=n_modes,
        fno_n_layers=n_layers,
    )
    info = {
        "n_features": n_features,
        "enc_h1": enc_h1,
        "enc_h2": enc_h2,
        "context_dim": context_dim,
        "fno_in_channels": lift_in_channels,
        "fno_hidden_channels": hidden_channels,
        "fno_out_channels": out_channels,
        "fno_n_modes": n_modes,
        "fno_n_layers": n_layers,
    }
    return model, info


@st.cache_data(show_spinner=False)
def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "patient_id" not in df.columns:
        raise KeyError("features CSV must contain a 'patient_id' column.")
    return df


@st.cache_resource(show_spinner=False)
def load_artifacts(csv_path: str, ckpt_path: str, device_str: str = "cpu") -> LoadedArtifacts:
    df = load_data(csv_path)

    ckpt = _safe_torch_load(ckpt_path)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise KeyError("Checkpoint must be a dict containing 'state_dict'.")

    state_dict = ckpt["state_dict"]
    feature_cols = ckpt.get("feature_cols", [])
    if not feature_cols:
        # fallback: assume all numeric columns except targets and identifiers
        drop = {"patient_id", "split"}
        for c in df.columns:
            if c.endswith("_days") or c.endswith("_event"):
                drop.add(c)
        feature_cols = [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]

    mu = np.asarray(ckpt.get("mu", np.zeros(len(feature_cols))), dtype=np.float32)
    sd = np.asarray(ckpt.get("sd", np.ones(len(feature_cols))), dtype=np.float32)
    t_steps = int(ckpt.get("t_steps", 64))
    tmax_pfs = float(ckpt.get("tmax_pfs", 2000.0))
    tmax_os = float(ckpt.get("tmax_os", 2000.0))

    model, info = _infer_model_from_state_dict(state_dict)
    model.load_state_dict(state_dict, strict=True)

    device = torch.device(device_str)
    model.to(device)
    model.eval()

    # Ensure feature_cols align to mu/sd length
    if len(mu) != len(feature_cols) or len(sd) != len(feature_cols):
        raise ValueError(
            f"Checkpoint scaler dims mismatch: len(feature_cols)={len(feature_cols)} "
            f"len(mu)={len(mu)} len(sd)={len(sd)}"
        )

    return LoadedArtifacts(
        df=df,
        feature_cols=feature_cols,
        mu=mu,
        sd=sd,
        t_steps=t_steps,
        tmax_pfs=tmax_pfs,
        tmax_os=tmax_os,
        model=model,
        device=device,
    )


# ----------------------------
# Survival math
# ----------------------------
def hazards_to_survival(h: np.ndarray, tmax: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    h: [T] non-negative hazard per step (piecewise-constant)
    returns: (t_days[T], S[T])
    """
    T = int(h.shape[0])
    dt = float(tmax) / float(T)
    H = np.cumsum(h) * dt
    S = np.exp(-H)
    t = np.linspace(0.0, float(tmax), T)
    return t, S


def median_time(t: np.ndarray, S: np.ndarray, p: float = 0.5) -> float:
    idx = np.where(S <= p)[0]
    if len(idx) == 0:
        return float(t[-1])
    return float(t[idx[0]])


def rmst_time(t: np.ndarray, S: np.ndarray) -> float:
    # Restricted mean survival time (area under S up to tmax)
    return float(np.trapz(S, t))


@torch.no_grad()
def predict_patient_curves(art: LoadedArtifacts, row: pd.Series) -> Dict:
    # Build standardized feature vector
    x = row.reindex(art.feature_cols)
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32).values
    xz = (x - art.mu) / (art.sd + 1e-8)

    xt = torch.from_numpy(xz[None, :]).to(art.device)

    y = art.model(xt, t_steps=art.t_steps, add_time_channel=True)  # [1, C, T]
    y = y.detach().cpu().float().numpy()[0]  # [C, T]

    # Convert to hazards (positive) via softplus
    hazards = np.log1p(np.exp(y))  # softplus

    # Determine channel mapping
    # If out_channels==1 → only PFS in demo; if >=2 → [PFS, OS]
    if hazards.ndim == 1:
        hazards = hazards[None, :]

    pfs_h = hazards[0]
    os_h = hazards[1] if hazards.shape[0] >= 2 else None

    t_pfs, S_pfs = hazards_to_survival(pfs_h, art.tmax_pfs)
    pred_med_pfs = median_time(t_pfs, S_pfs, p=0.5)
    pred_rmst_pfs = rmst_time(t_pfs, S_pfs)

    out = {
        "t_pfs": t_pfs,
        "S_pfs": S_pfs,
        "pred_med_pfs": pred_med_pfs,
        "pred_rmst_pfs": pred_rmst_pfs,
    }

    if os_h is not None:
        t_os, S_os = hazards_to_survival(os_h, art.tmax_os)
        out.update(
            t_os=t_os,
            S_os=S_os,
            pred_med_os=median_time(t_os, S_os, p=0.5),
            pred_rmst_os=rmst_time(t_os, S_os),
        )
    else:
        out.update(t_os=None, S_os=None, pred_med_os=np.nan, pred_rmst_os=np.nan)

    return out


# ----------------------------
# Patient facts extraction (robust to column naming)
# ----------------------------
def extract_observed(row: pd.Series) -> Dict:
    pfs_days_col = _first_present(row, ["obs_pfs_days", "pfi_days", "pfs_days", "PFS_days", "pfs_time_days"])
    pfs_evt_col = _first_present(row, ["obs_pfs_event", "pfi_event", "pfs_event", "PFS_event"])
    os_days_col = _first_present(row, ["obs_os_days", "os_days", "OS_days", "os_time_days"])
    os_evt_col = _first_present(row, ["obs_os_event", "os_event", "OS_event"])

    obs = {
        "pfs_days": _coerce_float(row[pfs_days_col]) if pfs_days_col else np.nan,
        "pfs_event": int(_coerce_float(row[pfs_evt_col], default=0.0)) if pfs_evt_col else None,
        "os_days": _coerce_float(row[os_days_col]) if os_days_col else np.nan,
        "os_event": int(_coerce_float(row[os_evt_col], default=0.0)) if os_evt_col else None,
    }
    return obs


def extract_demographics(row: pd.Series) -> Dict:
    age_col = _first_present(row, ["age", "age_at_diagnosis", "demographic_age", "age_years"])
    sex_col = _first_present(row, ["sex", "gender", "demographic_gender"])
    stage_col = _first_present(row, ["stage", "ajcc_pathologic_stage", "clinical_stage", "tumor_stage"])

    d = {
        "age": row[age_col] if age_col else None,
        "sex": row[sex_col] if sex_col else None,
        "stage": row[stage_col] if stage_col else None,
    }
    return d


def extract_treatment(row: pd.Series) -> Dict:
    # from luad_treatment_features.csv
    had_pharma = _first_present(row, ["tx_had_pharma", "had_pharma", "treatment_pharma"])
    had_rad = _first_present(row, ["tx_had_radiation", "had_radiation", "treatment_radiation"])
    had_surg = _first_present(row, ["tx_had_surgery", "had_surgery", "treatment_surgery"])
    intent = _first_present(row, ["tx_intent_any", "treatment_intent"])
    types_any = _first_present(row, ["tx_types_any", "treatment_types_any", "treatment_any"])

    t = {
        "pharma": int(_coerce_float(row[had_pharma], default=0.0)) if had_pharma else 0,
        "radiation": int(_coerce_float(row[had_rad], default=0.0)) if had_rad else 0,
        "surgery": int(_coerce_float(row[had_surg], default=0.0)) if had_surg else 0,
        "intent": str(row[intent]) if intent else None,
        "types_any": str(row[types_any]) if types_any else None,
    }
    return t


def extract_molecular_badges(row: pd.Series) -> Dict:
    """
    Returns a minimal set of "badge-ready" values. Uses what is available.
    """
    # TMB proxy from MAF features
    tmb_col = _first_present(row, ["tmb_proxy", "tmb", "tmb_mut_per_mb", "maf_tmb_proxy"])
    tmb = _coerce_float(row[tmb_col]) if tmb_col else np.nan
    tmb_band = "High" if np.isfinite(tmb) and tmb >= 10.0 else ("Low" if np.isfinite(tmb) else "NA")

    # PD-L1 proxy from RNA (CD274)
    pdl1_col = _first_present(row, ["CD274_tpm", "CD274_expr", "CD274_expr_tpm", "PDL1_tpm", "PDL1_expr"])
    pdl1 = _coerce_float(row[pdl1_col]) if pdl1_col else np.nan
    pdl1_band = "High" if np.isfinite(pdl1) and pdl1 >= 10.0 else ("Low" if np.isfinite(pdl1) else "NA")

    # Immune signature (if present) else a heuristic
    immune_col = _first_present(row, ["immune_score", "sig_immune", "immune_hot_score"])
    immune = _coerce_float(row[immune_col]) if immune_col else np.nan
    if np.isfinite(immune):
        immune_band = "Hot" if immune >= 0.0 else "Cold"
    else:
        # heuristic from PD-L1 + TMB
        if tmb_band == "High" and pdl1_band == "High":
            immune_band = "Hot"
        elif tmb_band == "Low" and pdl1_band == "Low":
            immune_band = "Cold"
        else:
            immune_band = "Intermediate"

    # Proliferation signature
    prolif_col = _first_present(row, ["prolif_score", "sig_proliferation", "proliferation_score"])
    prolif = _coerce_float(row[prolif_col]) if prolif_col else np.nan
    if np.isfinite(prolif):
        prolif_band = "High" if prolif >= 0.0 else "Low"
    else:
        # heuristic from MYC
        myc_col = _first_present(row, ["MYC_tpm", "MYC_expr", "MYC_expr_tpm"])
        myc = _coerce_float(row[myc_col]) if myc_col else np.nan
        prolif_band = "High" if np.isfinite(myc) and myc >= 20.0 else ("Low" if np.isfinite(myc) else "NA")

    # Hypoxia signature
    hyp_col = _first_present(row, ["hypoxia_score", "sig_hypoxia"])
    hyp = _coerce_float(row[hyp_col]) if hyp_col else np.nan
    if np.isfinite(hyp):
        hyp_band = "High" if hyp >= 0.0 else "Low"
    else:
        hyp_band = "NA"

    # Key mutation flag (if present)
    mut_flags = ["EGFR_mut", "KRAS_mut", "ALK_mut", "STK11_mut", "TP53_mut", "CDKN2A_mut"]
    key_mut = None
    for m in mut_flags:
        if m in row.index and int(_coerce_float(row[m], default=0.0)) == 1:
            key_mut = m.replace("_mut", "")
            break

    return {
        "tmb": tmb, "tmb_band": tmb_band,
        "pdl1": pdl1, "pdl1_band": pdl1_band,
        "immune_band": immune_band,
        "prolif_band": prolif_band,
        "hypoxia_band": hyp_band,
        "key_mut": key_mut,
    }


def extract_imaging_summary(row: pd.Series) -> Dict:
    vol_col = _first_present(row, ["tumor_volume_ml", "tumor_volume", "tumor_vol_ml"])
    diam_col = _first_present(row, ["tumor_longest_diam_mm", "tumor_diameter_mm", "tumor_longest_diam"])
    grade_col = _first_present(row, ["tumor_grade", "grade"])

    return {
        "tumor_volume_ml": _coerce_float(row[vol_col]) if vol_col else np.nan,
        "tumor_longest_diam_mm": _coerce_float(row[diam_col]) if diam_col else np.nan,
        "tumor_grade": row[grade_col] if grade_col else None,
    }


# ----------------------------
# Risk labeling (patient-centric + optional cohort comparison)
# ----------------------------
def risk_label_from_curve(t: np.ndarray, S: np.ndarray, mode: str, cohort_median: Optional[float] = None) -> Tuple[str, str]:
    """
    mode:
      - 'Absolute (PFS@12mo)' : high-risk if PFS survival probability at 12 months < 0.5
      - 'Relative (vs cohort median)' : high-risk if predicted median < cohort median
    """
    if mode.startswith("Absolute"):
        t12 = 365.0
        s12 = float(np.interp(t12, t, S))
        label = "High-risk" if s12 < 0.5 else "Low-risk"
        detail = f"PFS@12mo={s12:.2f}"
        return label, detail

    # Relative
    if cohort_median is None or not np.isfinite(cohort_median):
        cohort_median = float(np.median(t))
    med = median_time(t, S, p=0.5)
    label = "High-risk" if med < float(cohort_median) else "Low-risk"
    detail = f"pred_median={med:.0f}d vs cohort_median={cohort_median:.0f}d"
    return label, detail


def make_risk_assessment(row: pd.Series, badges: Dict, img: Dict, tx: Dict, pred_med_pfs: float) -> List[str]:
    bullets: List[str] = []

    # Tumor burden
    vol = img.get("tumor_volume_ml", np.nan)
    if np.isfinite(vol):
        if vol >= 30000:
            bullets.append(f"High baseline tumor burden (volume ≈ {vol:,.0f} ml).")
        elif vol >= 15000:
            bullets.append(f"Moderate tumor burden (volume ≈ {vol:,.0f} ml).")
        else:
            bullets.append(f"Lower tumor burden (volume ≈ {vol:,.0f} ml).")

    # Immune
    if badges.get("immune_band") == "Cold":
        bullets.append("Immune-cold proxy signature (lower IO response likelihood).")
    elif badges.get("immune_band") == "Hot":
        bullets.append("Immune-hot proxy signature (higher IO response likelihood).")

    # TMB / PD-L1
    if badges.get("tmb_band") in ("High", "Low"):
        bullets.append(f"TMB proxy: {badges['tmb_band']} ({badges.get('tmb', np.nan):.2f} mut/Mb).")
    if badges.get("pdl1_band") in ("High", "Low"):
        bullets.append(f"PD-L1 proxy (CD274 TPM): {badges['pdl1_band']} ({badges.get('pdl1', np.nan):.1f}).")

    # Driver
    if badges.get("key_mut"):
        bullets.append(f"Driver mutation flag detected: {badges['key_mut']} (impacts therapy stratification).")

    # Treatment history flags
    txs = []
    if tx.get("surgery", 0) == 1:
        txs.append("surgery")
    if tx.get("pharma", 0) == 1:
        txs.append("systemic")
    if tx.get("radiation", 0) == 1:
        txs.append("radiation")
    if txs:
        bullets.append(f"Recorded treatments present: {', '.join(txs)}.")

    # Model output statement
    bullets.append(f"Model forecast summary: predicted median PFS ≈ {pred_med_pfs:.0f} days (distribution shown in curve).")

    # Keep 3–5
    # Prioritize: tumor burden, immune, driver, treatments, model summary
    return bullets[:5]


# ----------------------------
# UI components
# ----------------------------
def inject_css():
    st.markdown(
        """
        <style>
        :root { color-scheme: dark; }
        .block-container { padding-top: 1.25rem; padding-bottom: 2rem; }
        div[data-testid="stSidebarContent"] { background: #111318; }
        .mev-card {
            border: 1px solid rgba(255,255,255,0.08);
            background: rgba(255,255,255,0.03);
            border-radius: 14px;
            padding: 14px 16px;
            margin-bottom: 10px;
        }
        .mev-card h3, .mev-card h4 { margin: 0.2rem 0 0.6rem 0; }
        .mev-metric-row { display: flex; gap: 18px; flex-wrap: wrap; margin-top: 6px; }
        .mev-metric { min-width: 160px; }
        .mev-k { font-size: 12px; opacity: 0.70; }
        .mev-v { font-size: 26px; font-weight: 650; }
        .badge {
            display:inline-block; padding: 3px 10px; border-radius: 999px;
            font-size: 12px; font-weight: 600; margin-left: 8px;
            border: 1px solid rgba(255,255,255,0.12);
            background: rgba(255,255,255,0.06);
        }
        .badge.red { background: rgba(255, 80, 80, 0.18); border-color: rgba(255, 80, 80, 0.35); }
        .badge.green { background: rgba(50, 220, 160, 0.14); border-color: rgba(50, 220, 160, 0.35); }
        .badge.blue { background: rgba(80, 160, 255, 0.14); border-color: rgba(80, 160, 255, 0.35); }
        .badge.orange { background: rgba(255, 180, 90, 0.14); border-color: rgba(255, 180, 90, 0.35); }
        .mev-small { font-size: 12px; opacity: 0.75; }
        .mev-hr { height: 1px; background: rgba(255,255,255,0.08); margin: 10px 0; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def badge_html(text: str, kind: str) -> str:
    kind = kind.lower()
    cls = "badge"
    if kind in ("high", "hot"):
        cls += " red"
    elif kind in ("low", "cold"):
        cls += " blue"
    elif kind in ("intermediate", "moderate"):
        cls += " orange"
    elif kind in ("ok", "good"):
        cls += " green"
    return f'<span class="{cls}">{text}</span>'


def render_patient_header(patient_id: str, split: str, risk: str, risk_detail: str,
                          pred_med_pfs: float, pred_med_os: float,
                          obs: Dict,
                          demo: Dict,
                          tx: Dict):
    # Format treatment string
    tx_parts = []
    if tx.get("surgery", 0) == 1: tx_parts.append("Surgery")
    if tx.get("pharma", 0) == 1: tx_parts.append("Systemic")
    if tx.get("radiation", 0) == 1: tx_parts.append("Radiation")
    tx_str = ", ".join(tx_parts) if tx_parts else "Not listed"

    st.markdown(
        f"""
        <div class="mev-card">
          <h3>{patient_id} · <span class="mev-small">{split}</span> · <b>{risk}</b> <span class="mev-small">({risk_detail})</span></h3>
          <div class="mev-metric-row">
            <div class="mev-metric"><div class="mev-k">Pred median PFS</div><div class="mev-v">{pred_med_pfs:.0f} d</div></div>
            <div class="mev-metric"><div class="mev-k">Pred median OS</div><div class="mev-v">{pred_med_os:.0f} d</div></div>
            <div class="mev-metric"><div class="mev-k">Observed PFS / OS</div><div class="mev-v">{obs.get("pfs_days", np.nan):.0f} / {obs.get("os_days", np.nan):.0f} d</div></div>
          </div>
          <div class="mev-hr"></div>
          <div class="mev-small">
            <b>At-a-glance:</b>
            Age: {demo.get("age","NA")} · Sex: {demo.get("sex","NA")} · Stage: {demo.get("stage","NA")} · Treatments: {tx_str}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def plot_survival_curve(t: np.ndarray, S: np.ndarray, title: str,
                        pred_med: float,
                        obs_days: float, obs_event: Optional[int],
                        cohort_median: Optional[float] = None) -> plt.Figure:
    fig = plt.figure(figsize=(7.0, 4.2), dpi=130)
    ax = fig.add_subplot(111)

    # Smooth display
    t2, S2 = _smooth_curve(t, S, dense=900)
    ax.plot(t2, S2, linewidth=2.2)

    # Pred median line
    ax.axvline(pred_med, linestyle="--", linewidth=1.3)
    ax.text(pred_med, 0.03, "pred median", rotation=90, va="bottom", ha="right", fontsize=9)

    # Observed marker line
    if np.isfinite(obs_days):
        ax.axvline(obs_days, linestyle=":", linewidth=1.3)
        y_obs = float(np.interp(obs_days, t, S))
        # circle = event, triangle = censored/unknown
        if obs_event == 1:
            ax.scatter([obs_days], [y_obs], marker="o", s=55)
        else:
            ax.scatter([obs_days], [y_obs], marker="^", s=55)
        ax.text(obs_days, 0.03, "observed", rotation=90, va="bottom", ha="left", fontsize=9)

    # Optional cohort median
    if cohort_median is not None and np.isfinite(cohort_median):
        ax.axvline(cohort_median, linestyle="--", linewidth=1.0, alpha=0.6)
        ax.text(cohort_median, 0.98, "cohort median", rotation=90, va="top", ha="right", fontsize=8, alpha=0.7)

    ax.set_title(title)
    ax.set_xlabel("Days")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.25)
    return fig


def render_badges_panel(badges: Dict):
    # Choose colors per badge semantics
    tmb_kind = "High" if badges["tmb_band"] == "High" else ("Low" if badges["tmb_band"] == "Low" else "NA")
    pdl1_kind = "High" if badges["pdl1_band"] == "High" else ("Low" if badges["pdl1_band"] == "Low" else "NA")

    immune_kind = badges["immune_band"]
    prolif_kind = badges["prolif_band"]
    hyp_kind = badges["hypoxia_band"]

    st.markdown(
        f"""
        <div class="mev-card">
          <h4>Molecular & Expression</h4>
          <div class="mev-small">
            TMB: {badges.get("tmb", np.nan):.2f} mut/Mb {badge_html(badges["tmb_band"], tmb_kind)}
          </div>
          <div class="mev-small" style="margin-top:6px;">
            PD-L1 (CD274): {badges.get("pdl1", np.nan):.1f} TPM {badge_html(badges["pdl1_band"], pdl1_kind)}
          </div>
          <div class="mev-small" style="margin-top:6px;">
            Immune: {badge_html(badges["immune_band"], badges["immune_band"])}
            &nbsp;&nbsp; Proliferation: {badge_html(badges["prolif_band"], badges["prolif_band"])}
            &nbsp;&nbsp; Hypoxia: {badge_html(badges["hypoxia_band"], badges["hypoxia_band"])}
          </div>
          <div class="mev-small" style="margin-top:6px;">
            Key mutation: <b>{badges.get("key_mut") or "Not listed"}</b>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_assessment(bullets: List[str], disclaimer: bool = True):
    b = "".join([f"<li>{x}</li>" for x in bullets])
    disc = ("<div class='mev-small' style='margin-top:8px; opacity:0.70;'>"
            "Decision-support demo only; not clinical guidance. Evidence strings are proxies from TCGA features."
            "</div>") if disclaimer else ""
    st.markdown(
        f"""
        <div class="mev-card">
          <h4>Risk Assessment (evidence-based summary)</h4>
          <ul style="margin-top:6px; margin-bottom:0; padding-left:18px;">
            {b}
          </ul>
          {disc}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_evidence_tabs(row: pd.Series, groups: Dict[str, List[str]]):
    tabs = st.tabs(list(groups.keys()))
    for t, cols in zip(tabs, groups.values()):
        with t:
            subset = []
            for c in cols:
                if c in row.index:
                    subset.append((c, row[c]))
            if not subset:
                st.info("No fields available for this tab in the current feature CSV.")
                continue
            df = pd.DataFrame(subset, columns=["field", "value"])
            st.dataframe(df, use_container_width=True, hide_index=True)


def top_deltas(a: pd.Series, b: pd.Series, cols: List[str], k: int = 10) -> pd.DataFrame:
    rows = []
    for c in cols:
        if c not in a.index or c not in b.index:
            continue
        av = _coerce_float(a[c])
        bv = _coerce_float(b[c])
        if np.isfinite(av) or np.isfinite(bv):
            rows.append((c, av, bv, (av - bv) if np.isfinite(av) and np.isfinite(bv) else np.nan))
    df = pd.DataFrame(rows, columns=["feature", "patient_A", "patient_B", "delta(A-B)"])
    # prioritize by absolute delta
    df["abs_delta"] = df["delta(A-B)"].abs()
    df = df.sort_values("abs_delta", ascending=False).drop(columns=["abs_delta"])
    return df.head(k)


# ----------------------------
# Main UI
# ----------------------------
def main():
    st.set_page_config(page_title="Mevreon NSCLC Stage-2 Demo", layout="wide")
    inject_css()

    st.title("Mevreon NSCLC Stage-2 Demo — Multimodal Fusion → PFS/OS Forecast")
    st.caption(
        "Prototype on TCGA-LUAD style inputs. The value is end-to-end fusion (imaging + RNA + mutations + clinical/biospecimen) "
        "and survival forecasting with evidence surfaced alongside the curves."
    )

    # Sidebar: paths
    st.sidebar.header("Data / Model")
    data_csv = st.sidebar.text_input("Features CSV", value=DEFAULT_DATA_CSV)
    ckpt_path = st.sidebar.text_input("Model checkpoint", value=DEFAULT_CKPT)
    device = st.sidebar.selectbox("Device", ["cpu", "cuda"], index=0)

    # Sidebar: risk mode
    st.sidebar.header("Risk labeling")
    risk_mode = st.sidebar.selectbox(
        "Risk mode",
        ["Absolute (PFS@12mo)", "Relative (vs cohort median)"],
        index=0,
        help="Absolute uses PFS survival probability at 12 months; Relative compares predicted median vs cohort median.",
    )

    # Sidebar: scenario toggling
    st.sidebar.header("Scenario toggling (what-if)")
    enable_whatif = st.sidebar.checkbox("Enable scenario toggling", value=False)
    st.sidebar.caption("This is inference-time what-if. It modifies selected features and reruns the model; no retraining.")

    # Load
    try:
        art = load_artifacts(data_csv, ckpt_path, device_str=device)
    except Exception as e:
        st.error(f"Failed to load inputs: {e}")
        st.stop()

    df = art.df.copy()

    # Ensure split exists for display
    if "split" not in df.columns:
        df["split"] = "UNK"

    # Patient selection table in sidebar
    st.sidebar.header("Patient selection")
    mode = st.sidebar.radio("Mode", ["Single patient", "Compare patients"], index=0)

    search = st.sidebar.text_input("Search patient_id (contains)", value="")
    view = df[["patient_id", "split"]].copy()
    # Add observed PFS if present
    pfs_col = "obs_pfs_days" if "obs_pfs_days" in df.columns else ("pfi_days" if "pfi_days" in df.columns else None)
    if pfs_col:
        view[pfs_col] = df[pfs_col]
    if search.strip():
        view = view[view["patient_id"].str.contains(search.strip(), case=False, na=False)]
    st.sidebar.dataframe(view.head(50), use_container_width=True, hide_index=True)

    patient_ids = df["patient_id"].tolist()

    # Cohort medians for reference
    obs_pfs = df[pfs_col].dropna().astype(float) if pfs_col else pd.Series(dtype=float)
    cohort_median_pfs = float(obs_pfs.median()) if len(obs_pfs) else np.nan
    os_col = "obs_os_days" if "obs_os_days" in df.columns else ("os_days" if "os_days" in df.columns else None)
    obs_os = df[os_col].dropna().astype(float) if os_col else pd.Series(dtype=float)
    cohort_median_os = float(obs_os.median()) if len(obs_os) else np.nan

    # Feature groups for tabs (best-effort, based on columns present)
    cols = list(df.columns)

    imaging_cols = [c for c in cols if c.startswith("rad_") or c.startswith("tumor_")]
    rna_cols = [c for c in cols if c.endswith("_tpm") or c.endswith("_expr") or c.startswith("sig_")]
    maf_cols = [c for c in cols if c.endswith("_mut") or c.startswith("tmb")]
    clinical_cols = [c for c in cols if "age" in c or "sex" in c or "gender" in c or "stage" in c]
    bios_cols = [c for c in cols if "biospec" in c or "sample" in c or "aliquot" in c]
    tx_cols = [c for c in cols if c.startswith("tx_")]

    groups = {
        "Imaging": imaging_cols[:30],
        "RNA + signatures": rna_cols[:30],
        "Mutations + TMB": maf_cols[:30],
        "Clinical": clinical_cols[:30],
        "Biospecimen": bios_cols[:30],
        "Treatment": tx_cols[:30],
        "Raw profile": art.feature_cols[:50],
    }

    # Layout
    left, right = st.columns([1.15, 1.0], gap="large")

    # ---------------- Single patient ----------------
    if mode == "Single patient":
        with st.sidebar:
            sel = st.selectbox("Choose a patient_id", patient_ids, index=0)

        row = df[df["patient_id"] == sel].iloc[0].copy()

        # Optional what-if: edit a few features if present
        if enable_whatif:
            st.sidebar.subheader("What-if controls")
            # toggles mapped to common tx columns if present
            for flag in ["tx_had_pharma", "tx_had_radiation", "tx_had_surgery"]:
                if flag in row.index:
                    row[flag] = 1.0 if st.sidebar.checkbox(flag, value=bool(int(_coerce_float(row[flag], 0)))) else 0.0

        pred = predict_patient_curves(art, row)
        obs = extract_observed(row)
        demo = extract_demographics(row)
        tx = extract_treatment(row)
        badges = extract_molecular_badges(row)
        img = extract_imaging_summary(row)

        risk, risk_detail = risk_label_from_curve(
            pred["t_pfs"], pred["S_pfs"], mode=risk_mode, cohort_median=cohort_median_pfs
        )

        with left:
            render_patient_header(
                patient_id=sel,
                split=str(row.get("split", "UNK")),
                risk=risk,
                risk_detail=risk_detail,
                pred_med_pfs=pred["pred_med_pfs"],
                pred_med_os=float(pred.get("pred_med_os", np.nan)),
                obs=obs,
                demo=demo,
                tx=tx,
            )
            render_badges_panel(badges)

            bullets = make_risk_assessment(row, badges, img, tx, pred["pred_med_pfs"])
            render_risk_assessment(bullets, disclaimer=True)

            st.markdown("<div class='mev-card'><h4>Evidence (tabs)</h4></div>", unsafe_allow_html=True)
            render_evidence_tabs(row, groups)

        with right:
            st.subheader("Forecast curves")
            tab_p, tab_o = st.tabs(["PFS", "OS"])

            with tab_p:
                fig = plot_survival_curve(
                    pred["t_pfs"], pred["S_pfs"],
                    title="PFS Survival Forecast (predicted) with Observed Markers",
                    pred_med=pred["pred_med_pfs"],
                    obs_days=float(obs.get("pfs_days", np.nan)),
                    obs_event=obs.get("pfs_event", None),
                    cohort_median=cohort_median_pfs if risk_mode.startswith("Relative") else None,
                )
                st.pyplot(fig, use_container_width=True)
                st.caption("Dashed line = predicted median. Dotted line = observed time. Circle = event, triangle = censored/unknown.")

                # Key clarity metrics (to avoid the “median vs observed” confusion)
                s_obs = float(np.interp(float(obs.get("pfs_days", np.nan)), pred["t_pfs"], pred["S_pfs"])) if np.isfinite(obs.get("pfs_days", np.nan)) else np.nan
                s12 = float(np.interp(365.0, pred["t_pfs"], pred["S_pfs"]))
                st.write(
                    {
                        "Predicted median PFS (S=0.5)": f"{pred['pred_med_pfs']:.0f} days",
                        "Predicted RMST (area under curve)": f"{pred['pred_rmst_pfs']:.0f} days",
                        "Predicted PFS probability at 12 months": f"{s12:.2f}",
                        "Predicted survival probability at observed PFS time": f"{s_obs:.2f}" if np.isfinite(s_obs) else "NA",
                    }
                )

            with tab_o:
                if pred.get("t_os") is None or pred.get("S_os") is None or not np.isfinite(float(pred.get("pred_med_os", np.nan))):
                    st.info("OS head not available in this checkpoint (out_channels=1). Train with OS enabled to show OS curves.")
                else:
                    fig = plot_survival_curve(
                        pred["t_os"], pred["S_os"],
                        title="OS Survival Forecast (predicted) with Observed Markers",
                        pred_med=float(pred["pred_med_os"]),
                        obs_days=float(obs.get("os_days", np.nan)),
                        obs_event=obs.get("os_event", None),
                        cohort_median=cohort_median_os if risk_mode.startswith("Relative") else None,
                    )
                    st.pyplot(fig, use_container_width=True)
                    st.caption("Dashed line = predicted median. Dotted line = observed time. Circle = event, triangle = censored/unknown.")

                    s12 = float(np.interp(365.0, pred["t_os"], pred["S_os"]))
                    st.write(
                        {
                            "Predicted median OS (S=0.5)": f"{float(pred['pred_med_os']):.0f} days",
                            "Predicted RMST (area under curve)": f"{float(pred['pred_rmst_os']):.0f} days",
                            "Predicted OS probability at 12 months": f"{s12:.2f}",
                        }
                    )

    # ---------------- Compare patients ----------------
    else:
        with st.sidebar:
            sel = st.multiselect("Select up to 2 patients", patient_ids, default=patient_ids[:2])
            if len(sel) > 2:
                sel = sel[:2]
                st.warning("Selected >2; using first 2.")

        if len(sel) < 2:
            st.info("Select two patients to compare.")
            st.stop()

        a = df[df["patient_id"] == sel[0]].iloc[0].copy()
        b = df[df["patient_id"] == sel[1]].iloc[0].copy()

        # What-if controls apply to both (optional)
        if enable_whatif:
            st.sidebar.subheader("What-if controls (apply to both)")
            for flag in ["tx_had_pharma", "tx_had_radiation", "tx_had_surgery"]:
                if flag in a.index:
                    val = st.sidebar.checkbox(flag, value=bool(int(_coerce_float(a[flag], 0))), key=f"A_{flag}")
                    a[flag] = 1.0 if val else 0.0
                if flag in b.index:
                    val = st.sidebar.checkbox(flag, value=bool(int(_coerce_float(b[flag], 0))), key=f"B_{flag}")
                    b[flag] = 1.0 if val else 0.0

        pa = predict_patient_curves(art, a)
        pb = predict_patient_curves(art, b)

        obs_a, obs_b = extract_observed(a), extract_observed(b)
        demo_a, demo_b = extract_demographics(a), extract_demographics(b)
        tx_a, tx_b = extract_treatment(a), extract_treatment(b)
        bad_a, bad_b = extract_molecular_badges(a), extract_molecular_badges(b)
        img_a, img_b = extract_imaging_summary(a), extract_imaging_summary(b)

        risk_a, detail_a = risk_label_from_curve(pa["t_pfs"], pa["S_pfs"], mode=risk_mode, cohort_median=cohort_median_pfs)
        risk_b, detail_b = risk_label_from_curve(pb["t_pfs"], pb["S_pfs"], mode=risk_mode, cohort_median=cohort_median_pfs)

        with left:
            c1, c2 = st.columns(2, gap="large")
            with c1:
                render_patient_header(sel[0], str(a.get("split","UNK")), risk_a, detail_a, pa["pred_med_pfs"], float(pa.get("pred_med_os", np.nan)), obs_a, demo_a, tx_a)
                render_badges_panel(bad_a)
                bullets = make_risk_assessment(a, bad_a, img_a, tx_a, pa["pred_med_pfs"])
                render_risk_assessment(bullets)
                st.markdown("<div class='mev-card'><h4>Evidence</h4></div>", unsafe_allow_html=True)
                render_evidence_tabs(a, groups)

            with c2:
                render_patient_header(sel[1], str(b.get("split","UNK")), risk_b, detail_b, pb["pred_med_pfs"], float(pb.get("pred_med_os", np.nan)), obs_b, demo_b, tx_b)
                render_badges_panel(bad_b)
                bullets = make_risk_assessment(b, bad_b, img_b, tx_b, pb["pred_med_pfs"])
                render_risk_assessment(bullets)
                st.markdown("<div class='mev-card'><h4>Evidence</h4></div>", unsafe_allow_html=True)
                render_evidence_tabs(b, groups)

            # Differences (high value / low effort)
            st.markdown("<div class='mev-card'><h4>Top differences (A vs B)</h4></div>", unsafe_allow_html=True)
            delta_cols = []
            for c in ["tmb_proxy", "CD274_tpm", "immune_score", "tumor_volume_ml", "tumor_longest_diam_mm",
                      "stage", "tx_had_pharma", "tx_had_radiation", "tx_had_surgery"]:
                if c in a.index and c in b.index:
                    delta_cols.append(c)
            if not delta_cols:
                # fallback: pick a few numeric columns
                num_cols = [c for c in art.feature_cols if c in a.index and c in b.index]
                delta_cols = num_cols[:15]
            st.dataframe(top_deltas(a, b, delta_cols, k=10), use_container_width=True, hide_index=True)

        with right:
            st.subheader("Forecast curve overlay (PFS)")
            fig = plt.figure(figsize=(7.0, 4.2), dpi=130)
            ax = fig.add_subplot(111)

            for pid, p, obs in [(sel[0], pa, obs_a), (sel[1], pb, obs_b)]:
                t2, S2 = _smooth_curve(p["t_pfs"], p["S_pfs"], dense=900)
                ax.plot(t2, S2, linewidth=2.0, label=f"{pid} (pred_med={p['pred_med_pfs']:.0f}d)")
                # observed marker
                od = float(obs.get("pfs_days", np.nan))
                if np.isfinite(od):
                    y = float(np.interp(od, p["t_pfs"], p["S_pfs"]))
                    ax.scatter([od], [y], s=45)

            ax.set_title("PFS Survival Forecasts (predicted) with Observed Points")
            ax.set_xlabel("Days")
            ax.set_ylabel("Survival probability")
            ax.set_ylim(0.0, 1.02)
            ax.grid(True, alpha=0.25)
            ax.legend(loc="upper right", fontsize=8)
            st.pyplot(fig, use_container_width=True)

            st.subheader("Patient comparison table")
            rows = []
            for pid, r, p, obs in [(sel[0], a, pa, obs_a), (sel[1], b, pb, obs_b)]:
                rows.append({
                    "patient_id": pid,
                    "split": str(r.get("split","UNK")),
                    "obs_pfs_days": obs.get("pfs_days", np.nan),
                    "obs_pfs_event": obs.get("pfs_event", None),
                    "pred_median_pfs_days": p["pred_med_pfs"],
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            st.markdown("### How to explain this (VC/Pharma talk-track)")
            st.markdown(
                "- Curves are *probabilistic forecasts* S(t), conditioned on multimodal evidence.\n"
                "- **Observed PFS/OS** is the historical outcome time from TCGA-CDR; the model estimates the whole distribution, not a single point.\n"
                "- **Pred median** is a standard summary (time where S(t)=0.5). We also show RMST and PFS@12mo for clarity.\n"
                "- Evidence tabs explain why the curve is high/low (tumor burden, immune proxies, driver flags, treatment presence).\n"
                "- In production, larger cohorts + longitudinal/treatment timing data improves calibration and allows scenario simulation."
            )


if __name__ == "__main__":
    main()
