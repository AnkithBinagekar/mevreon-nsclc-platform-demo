"""Mevreon NSCLC Stage-2 Demo — Multimodal Fusion → PFS/OS Forecast

This app is intentionally **checkpoint-driven**:
- It reconstructs the model architecture from the checkpoint's `state_dict` tensor shapes.
- It uses `feature_cols` + (`mu`,`sd`) from the checkpoint for consistent preprocessing.

It does NOT change training artifacts. It only changes UI + inference plumbing.

Run:
  streamlit run app_stage2_plus_fixed.py

Default paths assume you run from the project root:
  - features CSV: data_out/luad_features_with_imaging.csv
  - checkpoint : models/fno_survival_stage2_pfs_os.pt
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

import torch
import torch.nn as nn

import matplotlib.pyplot as plt


# ---------------------------
# Utilities
# ---------------------------

def _exists(path: str) -> bool:
    try:
        return path is not None and len(path) > 0 and os.path.exists(path)
    except Exception:
        return False


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _safe_float(x, default=np.nan) -> float:
    try:
        if x is None:
            return float(default)
        if isinstance(x, str) and x.strip() == "":
            return float(default)
        return float(x)
    except Exception:
        return float(default)


def _fmt_days(d: float) -> str:
    if not np.isfinite(d):
        return "—"
    return f"{int(round(d))} d"


def _fmt_num(x: float, nd=2) -> str:
    if not np.isfinite(x):
        return "—"
    return f"{x:.{nd}f}"


# ---------------------------
# Model reconstruction (checkpoint-driven)
# ---------------------------

@dataclass
class CkptConfig:
    feature_cols: List[str]
    mu: np.ndarray
    sd: np.ndarray
    t_steps: int
    tmax_pfs: float
    tmax_os: float


def _strip_prefix(state_dict: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in state_dict.items():
        if k.startswith(prefix):
            out[k[len(prefix):]] = v
    return out


def _remove_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    # handle DataParallel / DDP checkpoints
    if any(k.startswith("module.") for k in state_dict.keys()):
        return {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    return state_dict


def _infer_encoder_from_state(sd: Dict[str, torch.Tensor]) -> nn.Sequential:
    """Rebuild `encoder` as an nn.Sequential matching parameter indices in state_dict.

    Expected keys: encoder.<idx>.weight / bias
    Example indices: 0, 3, 5  (with GELU/Dropout/Identity at gaps)
    """
    # collect linear layer indices and shapes
    pat = re.compile(r"^encoder\.(\d+)\.weight$")
    idxs = []
    shapes = {}
    for k, v in sd.items():
        m = pat.match(k)
        if m:
            i = int(m.group(1))
            idxs.append(i)
            shapes[i] = tuple(v.shape)  # (out, in)

    if not idxs:
        raise KeyError("Could not find encoder.*.weight in checkpoint state_dict")

    idxs = sorted(set(idxs))
    max_i = max(idxs)

    modules: List[nn.Module] = []
    # build placeholder modules up to max index (inclusive)
    for i in range(max_i + 1):
        if i in shapes:
            out_dim, in_dim = shapes[i]
            modules.append(nn.Linear(in_dim, out_dim))
        else:
            # Heuristic: use GELU for common activation slots, Identity elsewhere.
            # (Dropout has no parameters; in eval() it is disabled anyway.)
            if i in (1, 4):
                modules.append(nn.GELU())
            elif i in (2,):
                modules.append(nn.Dropout(p=0.0))
            else:
                modules.append(nn.Identity())

    return nn.Sequential(*modules)


def _infer_fno_config_from_state(sd_fno: Dict[str, torch.Tensor]) -> Tuple[Dict, int]:
    """Infer an FNO constructor config from FNO-prefixed state_dict.

    Returns:
      (fno_kwargs, out_channels)
    """
    # infer n_layers, hidden_channels, n_modes from spectral conv weights
    conv_pat = re.compile(r"^fno_blocks\.convs\.(\d+)\.weight\.tensor$")
    conv_idxs = []
    conv0 = None
    for k, v in sd_fno.items():
        m = conv_pat.match(k)
        if m:
            i = int(m.group(1))
            conv_idxs.append(i)
            if i == 0:
                conv0 = v
    if conv0 is None:
        raise KeyError("Could not find fno_blocks.convs.0.weight.tensor in checkpoint")

    n_layers = max(conv_idxs) + 1 if conv_idxs else 4
    hidden_channels = int(conv0.shape[0])
    n_modes_1d = int(conv0.shape[-1])

    # infer in_channels + lifting/projection channels
    if "lifting.fcs.0.weight" not in sd_fno:
        raise KeyError("Could not find lifting.fcs.0.weight in checkpoint (FNO lifting)")
    lifting_w = sd_fno["lifting.fcs.0.weight"]
    lifting_channels = int(lifting_w.shape[0])
    in_channels = int(lifting_w.shape[1])

    # projection out_channels: take the *last* projection fc weight if present
    out_channels = 1
    proj_pat = re.compile(r"^projection\.fcs\.(\d+)\.weight$")
    proj_idxs = []
    proj_shapes = {}
    for k, v in sd_fno.items():
        m = proj_pat.match(k)
        if m:
            i = int(m.group(1))
            proj_idxs.append(i)
            proj_shapes[i] = tuple(v.shape)
    projection_channels = lifting_channels
    if proj_idxs:
        proj_idxs = sorted(set(proj_idxs))
        first_i = proj_idxs[0]
        last_i = proj_idxs[-1]
        # conv1d weight shape is (out_ch, in_ch, 1)
        projection_channels = int(proj_shapes[first_i][0])
        out_channels = int(proj_shapes[last_i][0])

    fno_kwargs = dict(
        n_modes=(n_modes_1d,),
        hidden_channels=hidden_channels,
        in_channels=in_channels,
        out_channels=out_channels,
        n_layers=n_layers,
        lifting_channels=lifting_channels,
        projection_channels=projection_channels,
    )
    return fno_kwargs, out_channels


class Stage2SurvivalModel(nn.Module):
    """Encoder → 1D-FNO over time → hazard sequences (PFS, OS)."""

    def __init__(self, encoder: nn.Sequential, fno: nn.Module, out_channels: int, t_steps: int):
        super().__init__()
        self.encoder = encoder
        self.fno = fno
        self.out_channels = out_channels
        self.t_steps = t_steps
        self.softplus = nn.Softplus(beta=1.0)

    def forward(self, x_features: torch.Tensor) -> torch.Tensor:
        """Return hazards of shape (B, out_channels, T)."""
        # x_features: (B, n_features)
        z = self.encoder(x_features)  # (B, context_dim)
        # build 1D time grid channel in [0,1]
        t = torch.linspace(0.0, 1.0, self.t_steps, device=z.device, dtype=z.dtype)
        t = t.view(1, 1, -1).repeat(z.shape[0], 1, 1)
        z_seq = z.unsqueeze(-1).repeat(1, 1, self.t_steps)
        x_seq = torch.cat([z_seq, t], dim=1)  # (B, context_dim+1, T)

        y = self.fno(x_seq)  # (B, out_channels, T)
        h = self.softplus(y)  # hazards must be >= 0
        return h


@st.cache_resource(show_spinner=False)
def load_model_and_ckpt(ckpt_path: str, device: str = "cpu") -> Tuple[Stage2SurvivalModel, CkptConfig]:
    if not _exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # PyTorch 2.6+ defaults weights_only=True; we want a classic dict checkpoint here.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise TypeError("Checkpoint must be a dict")

    # config
    feature_cols = list(ckpt.get("feature_cols", []))
    if not feature_cols:
        raise KeyError("Checkpoint missing 'feature_cols'")

    mu = _to_numpy(ckpt.get("mu"))
    sd = _to_numpy(ckpt.get("sd"))
    t_steps = int(ckpt.get("t_steps", 256))
    tmax_pfs = float(ckpt.get("tmax_pfs", 2000.0))
    tmax_os = float(ckpt.get("tmax_os", 4000.0))

    cfg = CkptConfig(feature_cols=feature_cols, mu=mu, sd=sd, t_steps=t_steps, tmax_pfs=tmax_pfs, tmax_os=tmax_os)

    # state dict
    sd_all = ckpt.get("state_dict") or ckpt.get("model_state_dict")
    if sd_all is None:
        raise KeyError("Checkpoint missing 'state_dict'")

    sd_all = _remove_module_prefix(sd_all)
    # some training code accidentally persisted _metadata
    if isinstance(sd_all, dict) and "_metadata" in sd_all:
        sd_all = {k: v for k, v in sd_all.items() if k != "_metadata"}

    # split encoder + fno
    sd_enc = {k: v for k, v in sd_all.items() if k.startswith("encoder.")}
    sd_fno = _strip_prefix(sd_all, "fno.")

    encoder = _infer_encoder_from_state(sd_enc)

    # FNO import is intentionally here to surface error early in UI.
    try:
        from neuralop.models import FNO  # type: ignore
    except Exception as e:
        raise ImportError(
            "Could not import neuralop.models.FNO. Install neuralop (neuraloperator) in this env."  # noqa: E501
        ) from e

    fno_kwargs, out_channels = _infer_fno_config_from_state(sd_fno)
    fno = FNO(**fno_kwargs)

    model = Stage2SurvivalModel(encoder=encoder, fno=fno, out_channels=out_channels, t_steps=t_steps)

    # load weights (strict=True now that we reconstructed shapes from checkpoint)
    model.load_state_dict(sd_all, strict=True)
    model.to(device)
    model.eval()

    return model, cfg


# ---------------------------
# Data loading / preprocessing
# ---------------------------

@st.cache_data(show_spinner=False)
def load_features_csv(csv_path: str) -> pd.DataFrame:
    if not _exists(csv_path):
        raise FileNotFoundError(f"Features CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if "patient_id" not in df.columns:
        raise KeyError("Features CSV must contain 'patient_id'")
    return df


def build_x(row: pd.Series, feature_cols: List[str], mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    x = np.zeros((len(feature_cols),), dtype=np.float32)
    for i, c in enumerate(feature_cols):
        if c in row.index:
            v = row[c]
            if pd.isna(v):
                v = 0.0
            x[i] = float(v)
        else:
            x[i] = 0.0

    mu = np.asarray(mu, dtype=np.float32).reshape(-1)
    sd = np.asarray(sd, dtype=np.float32).reshape(-1)
    if mu.shape[0] == x.shape[0] and sd.shape[0] == x.shape[0]:
        x = (x - mu) / (sd + 1e-8)
    return x


# ---------------------------
# Survival curve helpers
# ---------------------------

def hazards_to_survival(h: np.ndarray, tmax: float) -> Tuple[np.ndarray, np.ndarray]:
    """Convert hazards (T,) to survival (T,) using S(t)=exp(-∫h dt)."""
    h = np.maximum(h.astype(np.float64), 0.0)
    T = h.shape[0]
    t = np.linspace(0.0, float(tmax), T, dtype=np.float64)
    dt = t[1] - t[0] if T > 1 else 1.0
    H = np.cumsum(h * dt)
    S = np.exp(-H)
    return t, S


def survival_median_time(t: np.ndarray, S: np.ndarray) -> float:
    """Median survival time (first time S(t) <= 0.5)."""
    if len(t) == 0:
        return np.nan
    # if never drops below 0.5, median is beyond horizon
    if np.all(S > 0.5):
        return float(t[-1])
    idx = np.argmax(S <= 0.5)
    if idx == 0:
        return float(t[0])
    # linear interpolation between points
    t0, t1 = t[idx - 1], t[idx]
    s0, s1 = S[idx - 1], S[idx]
    if s0 == s1:
        return float(t1)
    frac = (0.5 - s0) / (s1 - s0)
    return float(t0 + frac * (t1 - t0))


def survival_at_time(t: np.ndarray, S: np.ndarray, tq: float) -> float:
    if not np.isfinite(tq):
        return np.nan
    if tq <= t[0]:
        return float(S[0])
    if tq >= t[-1]:
        return float(S[-1])
    return float(np.interp(tq, t, S))


# ---------------------------
# Evidence extraction + badges
# ---------------------------

@dataclass
class Badge:
    label: str
    value: str
    tone: str  # "good" | "warn" | "bad" | "neutral"


def _tone_css(tone: str) -> str:
    if tone == "good":
        return "background: rgba(34,197,94,0.15); border: 1px solid rgba(34,197,94,0.35); color: #c7f9cc;"
    if tone == "warn":
        return "background: rgba(245,158,11,0.15); border: 1px solid rgba(245,158,11,0.35); color: #fde68a;"
    if tone == "bad":
        return "background: rgba(239,68,68,0.15); border: 1px solid rgba(239,68,68,0.35); color: #fecaca;"
    return "background: rgba(148,163,184,0.10); border: 1px solid rgba(148,163,184,0.25); color: #e5e7eb;"


def render_badges(badges: List[Badge]) -> None:
    if not badges:
        st.caption("No badge-able fields found in this dataset.")
        return
    parts = []
    for b in badges:
        css = _tone_css(b.tone)
        parts.append(
            f"<span style='display:inline-block; padding:6px 10px; margin:4px 6px 4px 0; border-radius:999px; font-size:12px; {css}'>"
            f"<b>{b.label}</b>: {b.value}</span>"
        )
    st.markdown("".join(parts), unsafe_allow_html=True)


def build_badges(row: pd.Series, cohort_stats: Dict[str, float]) -> List[Badge]:
    badges: List[Badge] = []

    # TMB
    if "tmb_mut_mb" in row.index:
        tmb = _safe_float(row["tmb_mut_mb"])
        # use a clinically meaningful threshold when possible
        tone = "bad" if np.isfinite(tmb) and tmb >= 10.0 else "neutral"
        tone = "warn" if np.isfinite(tmb) and 5.0 <= tmb < 10.0 else tone
        tone = "good" if np.isfinite(tmb) and tmb < 5.0 else tone
        badges.append(Badge("TMB", f"{_fmt_num(tmb,2)} mut/Mb", tone))

    # PD-L1 proxy (CD274 expression)
    if "CD274_expr" in row.index:
        v = _safe_float(row["CD274_expr"])
        med = cohort_stats.get("CD274_expr_median", np.nan)
        tone = "neutral"
        if np.isfinite(v) and np.isfinite(med):
            tone = "good" if v >= med else "warn"
        badges.append(Badge("PD-L1 (CD274)", _fmt_num(v, 2), tone))

    # Immune score
    if "sig_immune_score" in row.index:
        v = _safe_float(row["sig_immune_score"])
        med = cohort_stats.get("sig_immune_score_median", np.nan)
        tone = "good" if np.isfinite(v) and np.isfinite(med) and v >= med else "warn"
        label = "Immune"
        val = "Hot" if np.isfinite(v) and np.isfinite(med) and v >= med else "Cold"
        badges.append(Badge(label, f"{val} ({_fmt_num(v,2)})", tone))

    # Proliferation
    if "sig_proliferation_score" in row.index:
        v = _safe_float(row["sig_proliferation_score"])
        med = cohort_stats.get("sig_proliferation_score_median", np.nan)
        tone = "warn" if np.isfinite(v) and np.isfinite(med) and v >= med else "good"
        val = "High" if np.isfinite(v) and np.isfinite(med) and v >= med else "Low"
        badges.append(Badge("Proliferation", f"{val} ({_fmt_num(v,2)})", tone))

    # Hypoxia
    if "sig_hypoxia_score" in row.index:
        v = _safe_float(row["sig_hypoxia_score"])
        med = cohort_stats.get("sig_hypoxia_score_median", np.nan)
        tone = "bad" if np.isfinite(v) and np.isfinite(med) and v >= med else "good"
        val = "High" if np.isfinite(v) and np.isfinite(med) and v >= med else "Low"
        badges.append(Badge("Hypoxia", f"{val} ({_fmt_num(v,2)})", tone))

    # EMT
    if "sig_emt_score" in row.index:
        v = _safe_float(row["sig_emt_score"])
        med = cohort_stats.get("sig_emt_score_median", np.nan)
        tone = "warn" if np.isfinite(v) and np.isfinite(med) and v >= med else "good"
        val = "High" if np.isfinite(v) and np.isfinite(med) and v >= med else "Low"
        badges.append(Badge("EMT", f"{val} ({_fmt_num(v,2)})", tone))

    # Key mutation (first present)
    mut_cols = [c for c in row.index if c.startswith("is_")]
    key_muts = []
    for c in mut_cols:
        if _safe_float(row[c], 0.0) >= 0.5:
            key_muts.append(c.replace("is_", ""))
    if key_muts:
        badges.append(Badge("Key mutation", ", ".join(key_muts[:2]), "neutral"))

    return badges


def cohort_medians(df: pd.DataFrame) -> Dict[str, float]:
    stats: Dict[str, float] = {}
    for c in ["CD274_expr", "sig_immune_score", "sig_proliferation_score", "sig_hypoxia_score", "sig_emt_score"]:
        if c in df.columns:
            stats[f"{c}_median"] = float(df[c].median())
    return stats


def derive_risk_label(
    pred_median_pfs_days: float,
    t_pfs: np.ndarray,
    S_pfs: np.ndarray,
    mode: str,
    cohort_median_pfs: Optional[float],
) -> Tuple[str, str]:
    """Return (label, reason)"""
    if mode == "Absolute (PFS@12mo)":
        s12 = survival_at_time(t_pfs, S_pfs, 365.0)
        if np.isfinite(s12) and s12 < 0.50:
            return "High-risk", f"PFS survival at 12 months is {s12:.2f} (<0.50)."
        return "Low-risk", f"PFS survival at 12 months is {s12:.2f} (≥0.50)."

    if mode == "Absolute (median PFS<12mo)":
        if np.isfinite(pred_median_pfs_days) and pred_median_pfs_days < 365.0:
            return "High-risk", f"Predicted median PFS is {_fmt_days(pred_median_pfs_days)} (<12 months)."
        return "Low-risk", f"Predicted median PFS is {_fmt_days(pred_median_pfs_days)} (≥12 months)."

    # Default: relative vs cohort median
    if cohort_median_pfs is not None and np.isfinite(cohort_median_pfs) and np.isfinite(pred_median_pfs_days):
        if pred_median_pfs_days < cohort_median_pfs:
            return "High-risk", f"Predicted median PFS {_fmt_days(pred_median_pfs_days)} is below cohort median ({_fmt_days(cohort_median_pfs)})."
        return "Low-risk", f"Predicted median PFS {_fmt_days(pred_median_pfs_days)} is above cohort median ({_fmt_days(cohort_median_pfs)})."

    # fallback
    return "—", "Risk label unavailable (missing cohort reference)."


def risk_assessment_bullets(row: pd.Series, stats: Dict[str, float]) -> List[str]:
    bullets: List[str] = []

    # Tumor burden
    if "tumor_volume_ml" in row.index:
        tv = _safe_float(row["tumor_volume_ml"])
        if np.isfinite(tv):
            med = stats.get("tumor_volume_ml_median", np.nan)
            if not np.isfinite(med):
                med = tv
            if tv >= med:
                bullets.append(f"Higher tumor volume ({_fmt_num(tv,1)} mL) suggests higher burden.")
            else:
                bullets.append(f"Lower tumor volume ({_fmt_num(tv,1)} mL) suggests lower burden.")

    # Immune
    if "sig_immune_score" in row.index:
        v = _safe_float(row["sig_immune_score"])
        med = stats.get("sig_immune_score_median", np.nan)
        if np.isfinite(v) and np.isfinite(med):
            if v >= med:
                bullets.append("Immune-hot signature (higher immune score) may indicate better IO sensitivity.")
            else:
                bullets.append("Immune-cold signature (lower immune score) may indicate weaker IO sensitivity.")

    # TMB / PD-L1
    if "tmb_mut_mb" in row.index:
        tmb = _safe_float(row["tmb_mut_mb"])
        if np.isfinite(tmb):
            if tmb >= 10:
                bullets.append("High TMB can correlate with neoantigen burden and IO benefit in some settings.")
            elif tmb < 5:
                bullets.append("Low TMB may reduce likelihood of IO benefit (context-dependent).")

    if "CD274_expr" in row.index:
        pdl1 = _safe_float(row["CD274_expr"])
        med = stats.get("CD274_expr_median", np.nan)
        if np.isfinite(pdl1) and np.isfinite(med):
            bullets.append("PD-L1 proxy (CD274) is " + ("higher" if pdl1 >= med else "lower") + " vs cohort median.")

    # Driver mutations (simple)
    for m in ["is_EGFR", "is_ALK", "is_KRAS", "is_STK11", "is_TP53", "is_CDKN2A"]:
        if m in row.index and _safe_float(row[m], 0.0) >= 0.5:
            bullets.append(f"Driver alteration detected: {m.replace('is_','')}.")
            break

    # Treatments (presence flags)
    tx = []
    for k, lbl in [("tx_had_surgery", "Surgery"), ("tx_had_radiation", "Radiation"), ("tx_had_pharma", "Systemic")]:
        if k in row.index and _safe_float(row[k], 0.0) >= 0.5:
            tx.append(lbl)
    if tx:
        bullets.append("Recorded treatments: " + ", ".join(tx) + ".")

    # keep 3–5
    return bullets[:5]


# ---------------------------
# Plotting
# ---------------------------


def plot_forecast(
    t: np.ndarray,
    S: np.ndarray,
    pred_median: float,
    obs_time: Optional[float],
    obs_event: Optional[float],
    title: str,
) -> plt.Figure:
    fig = plt.figure(figsize=(7.2, 4.2), dpi=140)
    ax = fig.add_subplot(111)

    ax.plot(t, S, linewidth=2.0)

    # predicted median
    if np.isfinite(pred_median):
        ax.axvline(pred_median, linestyle="--", linewidth=1.5)
        ax.text(pred_median, 0.05, "pred median", rotation=90, va="bottom", ha="right", fontsize=9)

    # observed marker
    if obs_time is not None and np.isfinite(obs_time):
        ax.axvline(obs_time, linestyle=":", linewidth=2.0)
        y = survival_at_time(t, S, float(obs_time))
        if obs_event is None or not np.isfinite(obs_event):
            marker = "^"
        else:
            marker = "o" if float(obs_event) >= 0.5 else "^"
        ax.scatter([obs_time], [y], marker=marker, s=60)
        ax.text(obs_time, min(0.98, y + 0.08), "observed", rotation=90, va="bottom", ha="left", fontsize=9)

    ax.set_title(title)
    ax.set_xlabel("Days")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.25)

    return fig


# ---------------------------
# UI
# ---------------------------

CSS = """
<style>
    .block-container { padding-top: 1.2rem; }
    .mev-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .mev-subtitle { color: rgba(255,255,255,0.65); font-size: 13px; }
    .mev-h1 { font-size: 2.0rem; font-weight: 800; margin-bottom: 0.2rem; }
    .mev-h2 { font-size: 1.15rem; font-weight: 700; margin: 0.4rem 0 0.6rem 0; }
    .mev-kv { display:flex; gap:14px; flex-wrap:wrap; }
    .mev-kv > div {
        background: rgba(255,255,255,0.02);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 12px;
        padding: 10px 12px;
        min-width: 160px;
    }
    .mev-k { color: rgba(255,255,255,0.65); font-size: 12px; }
    .mev-v { font-size: 22px; font-weight: 750; }
    .mev-muted { color: rgba(255,255,255,0.65); }

    /* reduce the "white table" effect */
    .stDataFrame, [data-testid="stDataFrame"] {
        background: rgba(255,255,255,0.02) !important;
        border-radius: 12px;
        border: 1px solid rgba(255,255,255,0.07);
    }
</style>
"""


def sidebar_config() -> Tuple[str, str, str, str]:
    st.sidebar.markdown("### Data / Model")

    default_csv = "data_out/luad_features_with_imaging.csv"
    default_ckpt = "models/fno_survival_stage2_pfs_os.pt"

    csv_path = st.sidebar.text_input("Features CSV", value=default_csv)
    ckpt_path = st.sidebar.text_input("Model checkpoint", value=default_ckpt)

    device = st.sidebar.selectbox("Device", options=["cpu", "cuda"], index=0)
    if device == "cuda" and not torch.cuda.is_available():
        st.sidebar.warning("CUDA not available in this environment; falling back to CPU.")
        device = "cpu"

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Risk labeling")
    risk_mode = st.sidebar.selectbox(
        "Risk mode",
        options=[
            "Absolute (PFS@12mo)",
            "Absolute (median PFS<12mo)",
            "Relative vs cohort median",
        ],
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Scenario toggling (what-if)")
    enable_whatif = st.sidebar.checkbox("Enable scenario toggling", value=False)

    return csv_path, ckpt_path, device, risk_mode, enable_whatif


def apply_whatif(row: pd.Series, enable: bool) -> pd.Series:
    if not enable:
        return row

    # Minimal high-signal toggles, inference-only.
    st.sidebar.caption("These toggles modify the input features for the selected patient and rerun inference (no retraining).")

    toggles = []
    for k, label in [
        ("tx_had_pharma", "Assume Systemic therapy"),
        ("tx_had_radiation", "Assume Radiation"),
        ("tx_had_surgery", "Assume Surgery"),
    ]:
        if k in row.index:
            current = bool(_safe_float(row[k], 0.0) >= 0.5)
            newv = st.sidebar.checkbox(label, value=current)
            toggles.append((k, 1.0 if newv else 0.0))

    row2 = row.copy()
    for k, v in toggles:
        row2[k] = v
    return row2


def patient_header_block(row: pd.Series, split: str, risk_label: str) -> None:
    pid = str(row.get("patient_id", "—"))

    age = row.get("age_at_diagnosis_years", np.nan)
    sex = row.get("gender", "—")
    stage = row.get("stage_simple", row.get("stage", "—"))

    tx = []
    if "tx_had_pharma" in row.index and _safe_float(row["tx_had_pharma"], 0.0) >= 0.5:
        tx.append("Systemic")
    if "tx_had_radiation" in row.index and _safe_float(row["tx_had_radiation"], 0.0) >= 0.5:
        tx.append("Radiation")
    if "tx_had_surgery" in row.index and _safe_float(row["tx_had_surgery"], 0.0) >= 0.5:
        tx.append("Surgery")

    tx_str = ", ".join(tx) if tx else "—"

    st.markdown(
        f"<div class='mev-card'>"
        f"<div class='mev-h2'>Patient {pid} · {split} · <span class='mev-muted'>{risk_label}</span></div>"
        f"<div class='mev-subtitle'>Age: {_fmt_num(_safe_float(age),0)} · Sex: {sex} · Stage: {stage} · Treatments: {tx_str}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def evidence_tabs(row: pd.Series, df_all: pd.DataFrame) -> None:
    # group columns by common prefixes
    cols_imaging = [c for c in row.index if c.startswith("rad_") or c.startswith("tumor_")]
    cols_sig = [c for c in row.index if c.startswith("sig_") or c.endswith("_expr")]
    cols_mut = [c for c in row.index if c.startswith("is_") or c.startswith("tmb")]
    cols_clin = [c for c in row.index if c in [
        "age_at_diagnosis_years", "gender", "stage_simple", "histology", "smoking_status",
        "race", "ethnicity", "days_to_death", "vital_status"
    ]]
    cols_bio = [c for c in row.index if c.startswith("bio_")]
    cols_tx = [c for c in row.index if c.startswith("tx_") or c.startswith("rt_") or c.startswith("drug_")]

    tabs = st.tabs(["Imaging", "RNA + signatures", "Mutations + TMB", "Clinical", "Biospecimen", "Treatment", "Raw profile"])

    def _show_cols(tab, cols: List[str]):
        with tab:
            if not cols:
                st.caption("No fields available in this category.")
            else:
                sub = pd.DataFrame({"feature": cols, "value": [row[c] for c in cols]})
                st.dataframe(sub, use_container_width=True, height=220)

    _show_cols(tabs[0], cols_imaging)
    _show_cols(tabs[1], cols_sig)
    _show_cols(tabs[2], cols_mut)
    _show_cols(tabs[3], cols_clin)
    _show_cols(tabs[4], cols_bio)
    _show_cols(tabs[5], cols_tx)

    with tabs[6]:
        st.dataframe(pd.DataFrame({"feature": row.index, "value": row.values}), use_container_width=True, height=260)


def predict_patient(model: Stage2SurvivalModel, cfg: CkptConfig, row: pd.Series, device: str) -> Dict[str, object]:
    x = build_x(row, cfg.feature_cols, cfg.mu, cfg.sd)
    xt = torch.tensor(x, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        h = model(xt).detach().cpu().numpy()[0]  # (C, T)

    # channel mapping: if C==1 assume PFS only
    if h.shape[0] == 1:
        h_pfs = h[0]
        h_os = None
    else:
        h_pfs = h[0]
        h_os = h[1]

    t_pfs, S_pfs = hazards_to_survival(h_pfs, cfg.tmax_pfs)
    pred_med_pfs = survival_median_time(t_pfs, S_pfs)

    out = {
        "t_pfs": t_pfs,
        "S_pfs": S_pfs,
        "pred_median_pfs": pred_med_pfs,
        "h_pfs": h_pfs,
    }

    if h_os is not None:
        t_os, S_os = hazards_to_survival(h_os, cfg.tmax_os)
        pred_med_os = survival_median_time(t_os, S_os)
        out.update({
            "t_os": t_os,
            "S_os": S_os,
            "pred_median_os": pred_med_os,
            "h_os": h_os,
        })
    else:
        out.update({
            "t_os": None,
            "S_os": None,
            "pred_median_os": np.nan,
            "h_os": None,
        })

    return out


def main() -> None:
    st.set_page_config(page_title="Mevreon NSCLC Stage-2 Demo", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    csv_path, ckpt_path, device, risk_mode, enable_whatif = sidebar_config()

    st.markdown("<div class='mev-h1'>Mevreon NSCLC Stage-2 Demo — Multimodal Fusion → PFS/OS Forecast</div>", unsafe_allow_html=True)
    st.caption(
        "Prototype on TCGA-LUAD style inputs. Value = end-to-end fusion (imaging + RNA + mutations + clinical/biospecimen) "
        "and survival forecasting with evidence surfaced alongside the curves."
    )

    try:
        df = load_features_csv(csv_path)
        model, cfg = load_model_and_ckpt(ckpt_path, device=device)
    except Exception as e:
        st.error(f"Failed to load inputs: {e}")
        st.stop()

    # Build split label from checkpoint if available
    # (The ckpt contains train_patient_ids/val_patient_ids; if absent, default unknown)
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        train_ids = set(map(str, ckpt.get("train_patient_ids", [])))
        val_ids = set(map(str, ckpt.get("val_patient_ids", [])))
    except Exception:
        train_ids, val_ids = set(), set()

    def split_of(pid: str) -> str:
        if pid in train_ids:
            return "TRAIN"
        if pid in val_ids:
            return "VAL"
        return "—"

    # Cohort medians for badges
    stats = cohort_medians(df)
    if "tumor_volume_ml" in df.columns:
        stats["tumor_volume_ml_median"] = float(df["tumor_volume_ml"].median())

    # Patient selection
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Patient selection")
    mode = st.sidebar.radio("Mode", ["Single patient", "Compare patients"], index=0)
    q = st.sidebar.text_input("Search patient_id (contains)", value="")

    df_view = df.copy()
    if q.strip():
        df_view = df_view[df_view["patient_id"].astype(str).str.contains(q.strip(), case=False, regex=False)]

    # table preview
    preview_cols = [c for c in ["patient_id", "pfi_days", "pfi_event", "os_days", "os_event"] if c in df_view.columns]
    st.sidebar.dataframe(df_view[preview_cols].head(200), use_container_width=True, height=200)

    if mode == "Single patient":
        pid = st.sidebar.selectbox("Select patient", options=df_view["patient_id"].astype(str).tolist())
        row0 = df[df["patient_id"].astype(str) == str(pid)].iloc[0]
        row = apply_whatif(row0, enable_whatif)

        pred = predict_patient(model, cfg, row, device=device)

        # observed
        obs_pfs_days = _safe_float(row.get("pfi_days", np.nan))
        obs_pfs_event = _safe_float(row.get("pfi_event", np.nan))
        obs_os_days = _safe_float(row.get("os_days", np.nan))
        obs_os_event = _safe_float(row.get("os_event", np.nan))

        # risk label
        cohort_median_pfs = float(df["pfi_days"].median()) if "pfi_days" in df.columns else None
        risk_label, risk_reason = derive_risk_label(
            pred_median_pfs_days=float(pred["pred_median_pfs"]),
            t_pfs=pred["t_pfs"],
            S_pfs=pred["S_pfs"],
            mode=risk_mode,
            cohort_median_pfs=cohort_median_pfs,
        )

        # layout
        left, right = st.columns([1.15, 1.0], gap="large")

        with left:
            patient_header_block(row, split_of(str(pid)), risk_label)

            st.markdown("<div class='mev-card'>", unsafe_allow_html=True)
            st.markdown("<div class='mev-h2'>Molecular & Expression</div>", unsafe_allow_html=True)
            render_badges(build_badges(row, stats))
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("<div class='mev-card'>", unsafe_allow_html=True)
            st.markdown("<div class='mev-h2'>Risk assessment</div>", unsafe_allow_html=True)
            bullets = risk_assessment_bullets(row, stats)
            if bullets:
                for b in bullets:
                    st.markdown(f"- {b}")
            st.caption(risk_reason)
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("<div class='mev-card'>", unsafe_allow_html=True)
            st.markdown("<div class='mev-h2'>Evidence (why the curve looks like this)</div>", unsafe_allow_html=True)
            evidence_tabs(row, df)
            st.markdown("</div>", unsafe_allow_html=True)

        with right:
            st.markdown("<div class='mev-card'>", unsafe_allow_html=True)
            st.markdown("<div class='mev-h2'>Forecast curves</div>", unsafe_allow_html=True)

            # summary KPIs
            kpi_html = (
                "<div class='mev-kv'>"
                f"<div><div class='mev-k'>Pred median PFS</div><div class='mev-v'>{_fmt_days(float(pred['pred_median_pfs']))}</div></div>"
                f"<div><div class='mev-k'>Pred median OS</div><div class='mev-v'>{_fmt_days(float(pred['pred_median_os']))}</div></div>"
                f"<div><div class='mev-k'>Observed PFS / OS</div><div class='mev-v'>{_fmt_days(obs_pfs_days)} / {_fmt_days(obs_os_days)}</div></div>"
                "</div>"
            )
            st.markdown(kpi_html, unsafe_allow_html=True)

            tab_pfs, tab_os = st.tabs(["PFS", "OS"])
            with tab_pfs:
                fig = plot_forecast(
                    pred["t_pfs"],
                    pred["S_pfs"],
                    float(pred["pred_median_pfs"]),
                    obs_pfs_days if np.isfinite(obs_pfs_days) else None,
                    obs_pfs_event if np.isfinite(obs_pfs_event) else None,
                    "PFS Survival Forecast (predicted) with Observed Marker",
                )
                st.pyplot(fig, use_container_width=True)
                st.caption("Dashed line = predicted median. Dotted line = observed time. Circle = event, triangle = censored/unknown.")

            with tab_os:
                if pred["t_os"] is None:
                    st.info("This checkpoint appears to be PFS-only (no OS head).")
                else:
                    fig = plot_forecast(
                        pred["t_os"],
                        pred["S_os"],
                        float(pred["pred_median_os"]),
                        obs_os_days if np.isfinite(obs_os_days) else None,
                        obs_os_event if np.isfinite(obs_os_event) else None,
                        "OS Survival Forecast (predicted) with Observed Marker",
                    )
                    st.pyplot(fig, use_container_width=True)
                    st.caption("Dashed line = predicted median. Dotted line = observed time. Circle = event, triangle = censored/unknown.")

            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("<div class='mev-card'>", unsafe_allow_html=True)
            st.markdown("<div class='mev-h2'>How to explain this to VC/Pharma</div>", unsafe_allow_html=True)
            st.markdown(
                "- The model outputs a **survival distribution** S(t) (a probability curve), not one deterministic time.\n"
                "- The **predicted median** is a standard single-number summary of that distribution (time when S(t)=0.5).\n"
                "- The **observed** PFS/OS is a historical outcome for this one patient (one sample from the distribution).\n"
                "- In production we evaluate with survival metrics (NLL, concordance, calibration) and use scenario toggles for what-if analysis."
            )
            st.markdown("</div>", unsafe_allow_html=True)

    else:
        # Compare patients
        st.sidebar.caption("Select up to 4 patients")
        selected = st.sidebar.multiselect(
            "Selected patients",
            options=df_view["patient_id"].astype(str).tolist(),
            default=df_view["patient_id"].astype(str).tolist()[:2],
            max_selections=4,
        )

        if len(selected) == 0:
            st.info("Select at least one patient to compare.")
            st.stop()

        rows = [df[df["patient_id"].astype(str) == str(pid)].iloc[0] for pid in selected]
        rows = [apply_whatif(r, enable_whatif) for r in rows]

        preds = [predict_patient(model, cfg, r, device=device) for r in rows]

        # Combined plot (PFS)
        st.markdown("<div class='mev-card'>", unsafe_allow_html=True)
        st.markdown("<div class='mev-h2'>Forecast curves</div>", unsafe_allow_html=True)
        fig = plt.figure(figsize=(7.6, 4.2), dpi=140)
        ax = fig.add_subplot(111)
        for pid, pr in zip(selected, preds):
            ax.plot(pr["t_pfs"], pr["S_pfs"], linewidth=2.0)
        ax.set_title("PFS Survival Forecast (multiple patients)")
        ax.set_xlabel("Days")
        ax.set_ylabel("Survival probability")
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, alpha=0.25)
        # minimal legend: just patient IDs
        ax.legend([str(p) for p in selected], fontsize=8, loc="upper right")
        st.pyplot(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # 2-column grid of cards
        n = len(selected)
        cols = st.columns(2, gap="large")

        for i, (pid, r, pr) in enumerate(zip(selected, rows, preds)):
            col = cols[i % 2]
            with col:
                obs_pfs_days = _safe_float(r.get("pfi_days", np.nan))
                obs_pfs_event = _safe_float(r.get("pfi_event", np.nan))
                cohort_median_pfs = float(df["pfi_days"].median()) if "pfi_days" in df.columns else None
                risk_label, _ = derive_risk_label(
                    pred_median_pfs_days=float(pr["pred_median_pfs"]),
                    t_pfs=pr["t_pfs"],
                    S_pfs=pr["S_pfs"],
                    mode=risk_mode,
                    cohort_median_pfs=cohort_median_pfs,
                )

                patient_header_block(r, split_of(str(pid)), risk_label)

                st.markdown("<div class='mev-card'>", unsafe_allow_html=True)
                st.markdown("<div class='mev-h2'>Molecular & Expression</div>", unsafe_allow_html=True)
                render_badges(build_badges(r, stats))
                st.markdown("</div>", unsafe_allow_html=True)

                st.markdown("<div class='mev-card'>", unsafe_allow_html=True)
                st.markdown("<div class='mev-h2'>PFS curve</div>", unsafe_allow_html=True)
                fig = plot_forecast(
                    pr["t_pfs"],
                    pr["S_pfs"],
                    float(pr["pred_median_pfs"]),
                    obs_pfs_days if np.isfinite(obs_pfs_days) else None,
                    obs_pfs_event if np.isfinite(obs_pfs_event) else None,
                    "PFS (predicted)",
                )
                st.pyplot(fig, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

                st.markdown("<div class='mev-card'>", unsafe_allow_html=True)
                st.markdown("<div class='mev-h2'>Risk assessment</div>", unsafe_allow_html=True)
                bullets = risk_assessment_bullets(r, stats)
                for b in bullets:
                    st.markdown(f"- {b}")
                st.markdown("</div>", unsafe_allow_html=True)

        # Differences row (only if exactly 2 patients)
        if len(selected) == 2:
            pid_a, pid_b = selected
            ra, rb = rows
            delta_cols = [
                "tmb_mut_mb", "CD274_expr", "sig_immune_score", "sig_proliferation_score", "sig_hypoxia_score",
                "tumor_volume_ml", "stage_simple", "tx_had_radiation", "tx_had_surgery", "tx_had_pharma",
            ]
            keep = [c for c in delta_cols if c in ra.index and c in rb.index]
            if keep:
                st.markdown("<div class='mev-card'>", unsafe_allow_html=True)
                st.markdown("<div class='mev-h2'>Key differences</div>", unsafe_allow_html=True)
                out = []
                for c in keep:
                    va, vb = ra[c], rb[c]
                    out.append([c, va, vb])
                ddf = pd.DataFrame(out, columns=["feature", pid_a, pid_b])
                st.dataframe(ddf, use_container_width=True, height=260)
                st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
