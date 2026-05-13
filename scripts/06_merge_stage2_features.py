#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


PLACEHOLDERS = {"--", "'--", "NA", "N/A", "na", "n/a", "None", "none", ""}


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing: {path}")
    return pd.read_csv(path)


def _clean_placeholders(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip()
            df[c] = df[c].replace(list(PLACEHOLDERS), np.nan)
    return df


def _stage_to_ord(stage: str) -> float:
    """
    Accepts strings like: 'Stage IA', 'Stage IB', 'Stage II', 'Stage IIIA', etc.
    Returns an ordinal float: I=1.x, II=2.x, III=3.x, IV=4.x (A/B/C add 0.1/0.2/0.3).
    """
    if stage is None or (isinstance(stage, float) and np.isnan(stage)):
        return np.nan
    s = str(stage).upper().replace("STAGE", "").strip()
    if not s:
        return np.nan

    # Extract Roman numeral part (I, II, III, IV) and optional suffix (A/B/C)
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
    add = 0.0
    if suffix:
        add = suf_map.get(suffix[0], 0.0)
    return base + add


def _smoking_onehots(status: str):
    """
    Normalize common TCGA smoking strings:
      'Current Smoker', 'Current reformed smoker for < 15 years', 'Former smoker', 'Never smoker', etc.
    """
    if status is None or (isinstance(status, float) and np.isnan(status)):
        return 0, 0, 0, 1  # unknown
    s = str(status).lower()
    current = int("current" in s)
    former = int(("former" in s) or ("reformed" in s))
    never = int("never" in s)
    unknown = int((current + former + never) == 0)
    return current, former, never, unknown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="data_out")
    ap.add_argument("--exome_mb", type=float, default=38.0)  # for TMB proxy -> mut/Mb
    args = ap.parse_args()

    base_dir = Path(__file__).resolve().parents[1]
    out_dir = base_dir / args.out_dir

    # --- Load core outcomes ---
    pfs = _clean_placeholders(_read_csv(out_dir / "luad_pfs.csv"))
    if "patient_id" not in pfs.columns:
        raise ValueError("luad_pfs.csv must contain patient_id")

    # --- Load omics (preferred: luad_omics_features.csv) ---
    omics_path = out_dir / "luad_omics_features.csv"
    legacy_path = out_dir / "luad_features.csv"  # legacy from your old step2

    if omics_path.exists():
        omics = _clean_placeholders(_read_csv(omics_path))
        # ensure patient_id exists
        if "patient_id" not in omics.columns:
            raise ValueError("luad_omics_features.csv must contain patient_id")
        # join outcomes if not already present
        if "pfi_days" not in omics.columns:
            omics = omics.merge(pfs, on="patient_id", how="inner")
    elif legacy_path.exists():
        omics = _clean_placeholders(_read_csv(legacy_path))
        if "patient_id" not in omics.columns:
            raise ValueError("luad_features.csv must contain patient_id")
    else:
        raise FileNotFoundError("Need either luad_omics_features.csv or luad_features.csv")

    # --- Optional branches ---
    def safe_load(name: str) -> pd.DataFrame | None:
        path = out_dir / name
        if path.exists():
            df = _clean_placeholders(_read_csv(path))
            if "patient_id" not in df.columns:
                raise ValueError(f"{name} must contain patient_id")
            return df
        return None

    maf = safe_load("luad_maf_features.csv")
    clin = safe_load("luad_clinical_features.csv")
    bio = safe_load("luad_biospecimen_features.csv")
    tx = safe_load("luad_treatment_features.csv")
    img = safe_load("luad_imaging_features.csv")

    # Anchor set: patients with omics (+ outcomes)
    merged = omics.copy()

    # Add missing flags before joins
    merged["missing_maf"] = 1
    merged["missing_clinical"] = 1
    merged["missing_biospecimen"] = 1
    merged["missing_treatment"] = 1
    merged["missing_imaging"] = 1

    if maf is not None:
        merged = merged.merge(maf, on="patient_id", how="left", suffixes=("", "_maf"))
        merged["missing_maf"] = merged[[c for c in maf.columns if c != "patient_id"]].isna().all(axis=1).astype(int)

        # Ensure tmb_mut_mb exists for training/UI credibility
        if "tmb_mut_mb" not in merged.columns:
            if "tmb_proxy" in merged.columns:
                merged["tmb_mut_mb"] = merged["tmb_proxy"] / float(args.exome_mb)
            elif "maf_mut_count_nonsyn" in merged.columns:
                merged["tmb_mut_mb"] = merged["maf_mut_count_nonsyn"] / float(args.exome_mb)

    if clin is not None:
        merged = merged.merge(clin, on="patient_id", how="left", suffixes=("", "_clin"))
        merged["missing_clinical"] = merged[[c for c in clin.columns if c != "patient_id"]].isna().all(axis=1).astype(int)

        # Standard numeric clinical columns for model
        if "gender" in merged.columns and "sex_female" not in merged.columns:
            merged["sex_female"] = (merged["gender"].astype(str).str.lower() == "female").astype(float)

        # age
        if "age_at_dx_years" in merged.columns:
            merged["age_years"] = pd.to_numeric(merged["age_at_dx_years"], errors="coerce")
        elif "age_at_dx_days" in merged.columns:
            merged["age_years"] = pd.to_numeric(merged["age_at_dx_days"], errors="coerce") / 365.25

        # stage
        if "ajcc_pathologic_stage" in merged.columns:
            merged["stage_ord"] = merged["ajcc_pathologic_stage"].apply(_stage_to_ord)

        # smoking one-hots (works once you fix exposure.tsv parsing)
        if "tobacco_smoking_status" in merged.columns:
            out = merged["tobacco_smoking_status"].apply(_smoking_onehots)
            merged["smoke_current"], merged["smoke_former"], merged["smoke_never"], merged["smoke_unknown"] = zip(*out)

        # pack years (only if your step4 parser extracts it)
        if "pack_years_smoked" in merged.columns:
            merged["pack_years_smoked"] = pd.to_numeric(merged["pack_years_smoked"], errors="coerce")

    if bio is not None:
        merged = merged.merge(bio, on="patient_id", how="left", suffixes=("", "_bio"))
        merged["missing_biospecimen"] = merged[[c for c in bio.columns if c != "patient_id"]].isna().all(axis=1).astype(int)

    if tx is not None:
        merged = merged.merge(tx, on="patient_id", how="left", suffixes=("", "_tx"))
        merged["missing_treatment"] = merged[[c for c in tx.columns if c != "patient_id"]].isna().all(axis=1).astype(int)

        # Standardize tx flags for model (keep originals too)
        for col in ["tx_had_pharma", "tx_had_radiation", "tx_had_surgery"]:
            if col in merged.columns:
                merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0.0)

    if img is not None:
        merged = merged.merge(img, on="patient_id", how="left", suffixes=("", "_img"))
        merged["missing_imaging"] = merged[[c for c in img.columns if c != "patient_id"]].isna().all(axis=1).astype(int)

    # --- Impute numeric NaNs (demo-friendly) ---
    numeric_cols = [c for c in merged.columns if c != "patient_id" and pd.api.types.is_numeric_dtype(merged[c])]
    for c in numeric_cols:
        if merged[c].isna().any():
            # binary-ish columns
            if set(merged[c].dropna().unique()).issubset({0, 0.0, 1, 1.0}):
                merged[c] = merged[c].fillna(0.0)
            else:
                merged[c] = merged[c].fillna(merged[c].median())

    out_path = out_dir / "luad_features_with_imaging.csv"
    merged.to_csv(out_path, index=False)

    # --- Print compact diagnostics ---
    print(f"[OK] Wrote {len(merged)} patients -> {out_path}")
    for flag in ["missing_maf", "missing_clinical", "missing_biospecimen", "missing_treatment", "missing_imaging"]:
        if flag in merged.columns:
            print(f"  {flag}: {int(merged[flag].sum())}/{len(merged)} missing")

    # Critical columns check (for Stage-2 UI credibility)
    must_have = ["pfi_days", "pfi_event", "os_days", "os_event"]
    for m in must_have:
        if m not in merged.columns:
            print(f"[WARN] Missing label column: {m} (check 01_build_luad_pfs.py output)")

    # smoking/purity might still be missing until Step4 parser is fixed
    if "tobacco_smoking_status" in merged.columns:
        nmiss = merged["tobacco_smoking_status"].isna().sum()
        if nmiss > 0:
            print(f"[WARN] tobacco_smoking_status missing for {nmiss}/{len(merged)}; fix Step4 exposure.tsv parsing.")
    purity_cols = [c for c in merged.columns if "tumor" in c.lower() and "pct" in c.lower()]
    if not purity_cols:
        print("[WARN] No tumor purity/QC cols found yet (expected from biospec slide.tsv after Step4 fix).")


if __name__ == "__main__":
    main()
