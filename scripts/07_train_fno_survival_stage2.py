#!/usr/bin/env python3
"""
Stage-2 survival trainer (PFS + OS) using neuralop FNO as a 1D time-hazard generator.

Input: data_out/luad_features_with_imaging.csv
Output: models/fno_survival_stage2_pfs_os.pt

Fixes included:
- neuralop FNO expects n_modes as a sequence => n_modes=(16,)
- robust best_state snapshot when state_dict includes non-tensor objects
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from neuralop.models import FNO


# -----------------------------
# Utilities: derived features
# -----------------------------
def _stage_to_ord(stage: str) -> float:
    if stage is None or (isinstance(stage, float) and np.isnan(stage)):
        return np.nan
    s = str(stage).upper().replace("STAGE", "").strip()
    if not s:
        return np.nan

    roman = ""
    suffix = ""
    for ch in s:
        if ch in "IV":
            roman += ch
        elif ch in "ABC":
            suffix += ch

    roman_map = {"I": 1.0, "II": 2.0, "III": 3.0, "IV": 4.0}
    base = roman_map.get(roman, np.nan)
    if np.isnan(base):
        return np.nan

    suf_map = {"A": 0.1, "B": 0.2, "C": 0.3}
    add = suf_map.get(suffix[0], 0.0) if suffix else 0.0
    return base + add


def _smoking_onehots(status: str):
    if status is None or (isinstance(status, float) and np.isnan(status)):
        return 0.0, 0.0, 0.0, 1.0
    s = str(status).lower()
    current = float("current" in s)
    former = float(("former" in s) or ("reformed" in s))
    never = float("never" in s)
    unknown = float((current + former + never) == 0.0)
    return current, former, never, unknown


# -----------------------------
# Survival loss (discrete-time)
# -----------------------------
def survival_nll(h_seq: torch.Tensor, t_days: torch.Tensor, e: torch.Tensor, t_max_days: float) -> torch.Tensor:
    """
    h_seq: [B, T]  hazard (>0)
    t_days: [B]    observed time in days
    e: [B]         1=event, 0=censored
    """
    B, T = h_seq.shape
    t_norm = (t_days / float(t_max_days)).clamp(0.0, 1.0)                     # [B]
    idx = torch.floor(t_norm * (T - 1)).long().clamp(0, T - 1)                # [B]
    dt = 1.0 / float(T - 1)

    H = torch.cumsum(h_seq, dim=1) * dt                                       # [B,T]
    H_t = H.gather(1, idx.view(-1, 1)).squeeze(1)                             # [B]
    h_t = h_seq.gather(1, idx.view(-1, 1)).squeeze(1)                         # [B]

    loglik = e * (torch.log(h_t + 1e-8) - H_t) + (1.0 - e) * (-H_t)
    return -loglik.mean()


# -----------------------------
# Model: features -> hazard(t)
# -----------------------------
class Stage2SurvivalModel(nn.Module):
    def __init__(self, n_features: int, t_steps: int = 64, ctx_dim: int = 32):
        super().__init__()
        self.t_steps = int(t_steps)
        self.ctx_dim = int(ctx_dim)

        self.encoder = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, ctx_dim),
        )

        # IMPORTANT: neuralop expects n_modes to be a sequence (n_dim = len(n_modes))
        self.fno = FNO(
            n_modes=(16,),              # <-- FIX for your neuralop version
            hidden_channels=64,
            in_channels=ctx_dim + 1,    # context channels + 1 time channel
            out_channels=2,             # 0=PFS hazard, 1=OS hazard
            n_layers=4,
        )

        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor, t_grid: torch.Tensor) -> torch.Tensor:
        """
        x: [B, F]
        t_grid: [T] in [0,1]
        returns hazards: [B, T, 2] (positive)
        """
        ctx = self.encoder(x)                               # [B,ctx]
        B = ctx.size(0)
        T = t_grid.numel()

        ctx_seq = ctx.unsqueeze(-1).expand(B, self.ctx_dim, T)         # [B,ctx,T]
        t_seq = t_grid.view(1, 1, T).expand(B, 1, T)                   # [B,1,T]
        fno_in = torch.cat([ctx_seq, t_seq], dim=1)                    # [B,ctx+1,T]

        y = self.fno(fno_in)                                           # [B,2,T]
        y = y.transpose(1, 2).contiguous()                             # [B,T,2]
        return self.softplus(y)


# -----------------------------
# Training
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_csv", type=str, default="data_out/luad_features_with_imaging.csv")
    ap.add_argument("--out_ckpt", type=str, default="models/fno_survival_stage2_pfs_os.pt")
    ap.add_argument("--t_steps", type=int, default=64)
    ap.add_argument("--tmax_pfs", type=float, default=2000.0)
    ap.add_argument("--tmax_os", type=float, default=4000.0)
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holdout_patient", type=str, default="")
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    base_dir = Path(__file__).resolve().parents[1]
    feat_path = base_dir / args.features_csv
    if not feat_path.exists():
        raise FileNotFoundError(f"Missing features CSV: {feat_path}")

    df = pd.read_csv(feat_path)
    if "patient_id" not in df.columns:
        raise ValueError("features CSV must contain 'patient_id'")

    # Required labels
    for c in ["pfi_days", "pfi_event", "os_days", "os_event"]:
        if c not in df.columns:
            raise ValueError(f"Missing label column '{c}' in {feat_path}")

    # Guardrails: drop unusable labels (demo-friendly)
    df["pfi_days"] = pd.to_numeric(df["pfi_days"], errors="coerce")
    df["pfi_event"] = pd.to_numeric(df["pfi_event"], errors="coerce")
    df["os_days"] = pd.to_numeric(df["os_days"], errors="coerce")
    df["os_event"] = pd.to_numeric(df["os_event"], errors="coerce")

    df = df.dropna(subset=["pfi_days", "pfi_event", "os_days", "os_event"])
    df = df[(df["pfi_days"] > 0) & (df["os_days"] > 0)].copy()

    # Derive commonly needed numeric fields if not present (makes trainer robust)
    if "sex_female" not in df.columns and "gender" in df.columns:
        df["sex_female"] = (df["gender"].astype(str).str.lower() == "female").astype(float)

    if "age_years" not in df.columns:
        if "age_at_dx_years" in df.columns:
            df["age_years"] = pd.to_numeric(df["age_at_dx_years"], errors="coerce")
        elif "age_at_dx_days" in df.columns:
            df["age_years"] = pd.to_numeric(df["age_at_dx_days"], errors="coerce") / 365.25

    if "stage_ord" not in df.columns and "ajcc_pathologic_stage" in df.columns:
        df["stage_ord"] = df["ajcc_pathologic_stage"].apply(_stage_to_ord)

    if "tobacco_smoking_status" in df.columns:
        if not all(c in df.columns for c in ["smoke_current", "smoke_former", "smoke_never", "smoke_unknown"]):
            oh = df["tobacco_smoking_status"].apply(_smoking_onehots)
            df["smoke_current"], df["smoke_former"], df["smoke_never"], df["smoke_unknown"] = zip(*oh)

    if "tmb_mut_mb" not in df.columns:
        if "tmb_proxy" in df.columns:
            df["tmb_mut_mb"] = pd.to_numeric(df["tmb_proxy"], errors="coerce") / 38.0
        elif "maf_mut_count_nonsyn" in df.columns:
            df["tmb_mut_mb"] = pd.to_numeric(df["maf_mut_count_nonsyn"], errors="coerce") / 38.0

    # Feature selection (curated Stage-2 set)
    imaging_cols = [c for c in ["tumor_volume_ml", "tumor_longest_diam_mm", "rad_firstorder_mean", "rad_glcm_entropy"] if c in df.columns]
    omics_expr_cols = [c for c in df.columns if c.endswith("_expr")]
    sig_cols = [c for c in df.columns if c.startswith("sig_")]
    maf_cols = [c for c in df.columns if c.startswith("mut_")]
    tmb_cols = [c for c in ["tmb_mut_mb", "tmb_proxy", "maf_mut_count_nonsyn"] if c in df.columns]
    clin_cols = [c for c in ["age_years", "sex_female", "stage_ord", "pack_years_smoked",
                             "smoke_current", "smoke_former", "smoke_never", "smoke_unknown"] if c in df.columns]
    tx_cols = [c for c in ["tx_had_pharma", "tx_had_radiation", "tx_had_surgery"] if c in df.columns]
    bio_cols = [c for c in df.columns if c.startswith("bio_") and pd.api.types.is_numeric_dtype(df[c])]

    feature_cols = sorted(set(imaging_cols + omics_expr_cols + sig_cols + maf_cols + tmb_cols + clin_cols + tx_cols + bio_cols))
    if len(feature_cols) < 5:
        raise ValueError(f"Too few selected features ({len(feature_cols)}). Check your merged CSV.")

    # Prepare arrays
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values.astype(np.float32)
    pfs_t = df["pfi_days"].values.astype(np.float32)
    pfs_e = df["pfi_event"].values.astype(np.float32)
    os_t = df["os_days"].values.astype(np.float32)
    os_e = df["os_event"].values.astype(np.float32)

    # Split
    if args.holdout_patient and args.holdout_patient in set(df["patient_id"].tolist()):
        is_val = (df["patient_id"] == args.holdout_patient).values
    else:
        idx = np.arange(len(df))
        np.random.shuffle(idx)
        split = max(1, int(0.2 * len(df)))
        is_val = np.zeros(len(df), dtype=bool)
        is_val[idx[:split]] = True

    X_tr, X_va = X[~is_val], X[is_val]
    pfs_t_tr, pfs_t_va = pfs_t[~is_val], pfs_t[is_val]
    pfs_e_tr, pfs_e_va = pfs_e[~is_val], pfs_e[is_val]
    os_t_tr, os_t_va = os_t[~is_val], os_t[is_val]
    os_e_tr, os_e_va = os_e[~is_val], os_e[is_val]

    # Standardize (train only)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    X_tr = (X_tr - mu) / sd
    X_va = (X_va - mu) / sd

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Stage2SurvivalModel(n_features=X_tr.shape[1], t_steps=args.t_steps).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    t_grid = torch.linspace(0, 1, int(args.t_steps), device=device)

    def run_epoch(Xb, pfs_tb, pfs_eb, os_tb, os_eb, train: bool) -> float:
        model.train(train)
        bs = min(int(args.batch_size), len(Xb))
        perm = np.random.permutation(len(Xb))
        total = 0.0
        n_batches = 0

        for i in range(0, len(Xb), bs):
            j = perm[i:i + bs]
            xb = torch.from_numpy(Xb[j]).to(device)
            pfs_t_ = torch.from_numpy(pfs_tb[j]).to(device)
            pfs_e_ = torch.from_numpy(pfs_eb[j]).to(device)
            os_t_ = torch.from_numpy(os_tb[j]).to(device)
            os_e_ = torch.from_numpy(os_eb[j]).to(device)

            haz = model(xb, t_grid)          # [B,T,2]
            pfs_h = haz[:, :, 0]             # [B,T]
            os_h = haz[:, :, 1]              # [B,T]

            loss = survival_nll(pfs_h, pfs_t_, pfs_e_, args.tmax_pfs) + survival_nll(os_h, os_t_, os_e_, args.tmax_os)

            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            total += float(loss.item())
            n_batches += 1

        return total / max(1, n_batches)

    best_val = float("inf")
    best_state = None

    for ep in range(1, int(args.epochs) + 1):
        tr = run_epoch(X_tr, pfs_t_tr, pfs_e_tr, os_t_tr, os_e_tr, train=True)
        va = run_epoch(X_va, pfs_t_va, pfs_e_va, os_t_va, os_e_va, train=False)

        if va < best_val:
            best_val = va
            # Robust snapshot: tensor-safe clone + deepcopy for non-tensors
            sd_dict = model.state_dict()
            best_state = {
                k: (v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v))
                for k, v in sd_dict.items()
            }

        if ep == 1 or ep % 50 == 0:
            print(f"ep={ep:04d}  train={tr:.4f}  val={va:.4f}  best_val={best_val:.4f}")

    if best_state is not None:
        # Some builds include a special _metadata entry; drop it
        if isinstance(best_state, dict) and "_metadata" in best_state:
            best_state = {k: v for k, v in best_state.items() if k != "_metadata"}
        model.load_state_dict(best_state, strict=False)


    ckpt = {
        "state_dict": model.state_dict(),
        "feature_cols": feature_cols,
        "mu": mu.astype(np.float32),
        "sd": sd.astype(np.float32),
        "t_steps": int(args.t_steps),
        "tmax_pfs": float(args.tmax_pfs),
        "tmax_os": float(args.tmax_os),
        "val_patient_ids": df.loc[is_val, "patient_id"].tolist(),
        "train_patient_ids": df.loc[~is_val, "patient_id"].tolist(),
    }

    out_path = base_dir / args.out_ckpt
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out_path)

    print(f"[OK] Saved checkpoint -> {out_path}")
    print(f"[OK] N patients: {len(df)} | train={len(ckpt['train_patient_ids'])} | val={len(ckpt['val_patient_ids'])}")
    print(f"[OK] Features used ({len(feature_cols)}):")
    for c in feature_cols:
        print(f"  - {c}")


if __name__ == "__main__":
    main()
