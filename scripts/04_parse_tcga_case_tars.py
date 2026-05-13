#!/usr/bin/env python3
"""
04_parse_tcga_case_tars.py

Parse TCGA "clinical.case-*.tar.gz" and "biospecimen.case-*.tar.gz" case bundles into:
  - luad_clinical_features.csv
  - luad_treatment_features.csv
  - luad_biospecimen_features.csv

Key improvements vs naive parsing:
  - pulls smoking/exposure fields from exposure.tsv (pack_years_smoked, smoking_status, onset/quit year)
  - pulls tumor purity/QC fields from biospecimen slide.tsv (percent_tumor_cells/nuclei, necrosis, etc.)
  - pulls RNA integrity number (RIN) from analyte.tsv (tumor samples)

The parser is conservative and robust to missing columns; fields not found remain blank.
"""
from __future__ import annotations
import argparse, tarfile, re
from pathlib import Path
import pandas as pd
import numpy as np

MISSING_TOKENS = {"--", "NA", "N/A", ""}

def clean_val(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    if s.startswith("'"):
        s = s[1:].strip()
    if s in MISSING_TOKENS:
        return np.nan
    return s

def to_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.map(clean_val), errors="coerce")

def read_tsv_from_tar(tar_path: Path, member_name: str) -> pd.DataFrame:
    with tarfile.open(tar_path, "r:gz") as tf:
        f = tf.extractfile(member_name)
        if f is None:
            return pd.DataFrame()
        return pd.read_csv(f, sep="\t", low_memory=False)

def list_members(tar_path: Path) -> set[str]:
    with tarfile.open(tar_path, "r:gz") as tf:
        return set(tf.getnames())

def find_member(members: set[str], candidate: str) -> str | None:
    # In these tarballs names are typically exact: clinical.tsv, exposure.tsv, sample.tsv, slide.tsv, analyte.tsv...
    return candidate if candidate in members else None

def categorize_treatment_type(tt: str) -> str:
    s = (tt or "").lower()
    if "radiation" in s:
        return "radiation"
    if "surgery" in s:
        return "surgery"
    if "pharmaceutical" in s or "systemic" in s or "chemotherapy" in s or "immunotherapy" in s or "targeted" in s:
        return "pharma"
    return "other"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clinical_tar_dir", default="clinical_tcga_luad", help="Dir containing clinical.case-*.tar.gz")
    ap.add_argument("--biospec_tar_dir", default="biospecimen_tcga_luad", help="Dir containing biospecimen.case-*.tar.gz")
    ap.add_argument("--out_dir", default="data_out", help="Output directory")
    args = ap.parse_args()

    clinical_dir = Path(args.clinical_tar_dir)
    bio_dir = Path(args.biospec_tar_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clinical_tars = sorted([p for p in clinical_dir.glob("*.tar.gz") if p.is_file()])
    bio_tars = sorted([p for p in bio_dir.glob("*.tar.gz") if p.is_file()])

    if not clinical_tars:
        raise FileNotFoundError(f"No clinical tar.gz found under {clinical_dir.resolve()}")
    if not bio_tars:
        raise FileNotFoundError(f"No biospecimen tar.gz found under {bio_dir.resolve()}")

    # Index biospecimen tars by patient id inferred from filename (tcga-xx-yyyy)
    def pid_from_name(p: Path) -> str | None:
        m = re.search(r"(tcga-\w\w-\w\w\w\w)", p.name.lower())
        return m.group(1).upper() if m else None

    bio_by_pid = {pid_from_name(p): p for p in bio_tars if pid_from_name(p)}

    clinical_rows = []
    tx_rows = []
    bio_rows = []

    for ctar in clinical_tars:
        members = list_members(ctar)
        clin_m = find_member(members, "clinical.tsv")
        exp_m = find_member(members, "exposure.tsv")
        fu_m = find_member(members, "follow_up.tsv")

        clin = read_tsv_from_tar(ctar, clin_m) if clin_m else pd.DataFrame()
        exp = read_tsv_from_tar(ctar, exp_m) if exp_m else pd.DataFrame()
        fu  = read_tsv_from_tar(ctar, fu_m)  if fu_m  else pd.DataFrame()

        if clin.empty:
            continue

        # Normalize missing tokens quickly
        for df in [clin, exp, fu]:
            if not df.empty:
                for col in df.columns:
                    if df[col].dtype == object:
                        df[col] = df[col].map(clean_val)

        # patient id
        pid = None
        if "cases.submitter_id" in clin.columns:
            pid = clean_val(clin["cases.submitter_id"].iloc[0])
        if not pid:
            pid = pid_from_name(ctar)
        if not pid:
            continue
        pid = pid.upper()

        # ---- Clinical/demographics/diagnosis fields (take first non-null across rows) ----
        def first_nonnull(df: pd.DataFrame, col: str):
            if df.empty or col not in df.columns:
                return np.nan
            s = df[col].dropna()
            return s.iloc[0] if len(s) else np.nan

        age_days = first_nonnull(clin, "demographic.days_to_birth")
        age_at_index = first_nonnull(clin, "demographic.age_at_index")
        # demographic.days_to_birth is negative. Prefer age_at_index if present.
        age_years = np.nan
        try:
            if pd.notna(age_at_index):
                age_years = float(age_at_index)
            elif pd.notna(age_days):
                age_years = abs(float(age_days)) / 365.25
        except Exception:
            age_years = np.nan

        # Smoking/exposure (from exposure.tsv)
        tobacco_status = np.nan
        pack_years = np.nan
        onset_year = np.nan
        quit_year = np.nan
        if not exp.empty:
            tobacco_status = first_nonnull(exp, "exposures.tobacco_smoking_status")
            pack_years = first_nonnull(exp, "exposures.pack_years_smoked")
            onset_year = first_nonnull(exp, "exposures.tobacco_smoking_onset_year")
            quit_year = first_nonnull(exp, "exposures.tobacco_smoking_quit_year")

        # Ensure numeric for relevant fields
        try:
            pack_years = float(pack_years) if pd.notna(pack_years) else np.nan
        except Exception:
            pack_years = np.nan
        for vname in ["onset_year","quit_year"]:
            v = locals()[vname]
            try:
                locals()[vname] = float(v) if pd.notna(v) else np.nan
            except Exception:
                locals()[vname] = np.nan

        clinical_rows.append({
            "patient_id": pid,
            "primary_site": first_nonnull(clin, "cases.primary_site"),
            "disease_type": first_nonnull(clin, "cases.disease_type"),
            "gender": first_nonnull(clin, "demographic.gender"),
            "race": first_nonnull(clin, "demographic.race"),
            "ethnicity": first_nonnull(clin, "demographic.ethnicity"),
            "age_at_dx_days": first_nonnull(clin, "diagnoses.days_to_birth"),  # may be absent; keep legacy
            "age_at_dx_years": age_years,
            "vital_status": first_nonnull(clin, "demographic.vital_status"),
            "days_to_death": first_nonnull(clin, "demographic.days_to_death"),
            "days_to_last_follow_up": first_nonnull(clin, "diagnoses.days_to_last_follow_up"),
            "ajcc_pathologic_stage": first_nonnull(clin, "diagnoses.ajcc_pathologic_stage"),
            "ajcc_pathologic_t": first_nonnull(clin, "diagnoses.ajcc_pathologic_t"),
            "ajcc_pathologic_n": first_nonnull(clin, "diagnoses.ajcc_pathologic_n"),
            "ajcc_pathologic_m": first_nonnull(clin, "diagnoses.ajcc_pathologic_m"),
            "tumor_grade": first_nonnull(clin, "diagnoses.tumor_grade"),
            "histology": first_nonnull(clin, "diagnoses.primary_diagnosis"),
            # exposure fields (critical for UI)
            "tobacco_smoking_status": tobacco_status,
            "pack_years_smoked": pack_years,
            "tobacco_smoking_onset_year": onset_year,
            "tobacco_smoking_quit_year": quit_year,
        })

        # ---- Treatments (clinical.tsv contains treatments.* columns; one row per treatment episode) ----
        if "treatments.treatment_type" in clin.columns:
            tt = clin["treatments.treatment_type"].dropna().tolist()
            intent = clin["treatments.treatment_intent_type"].dropna().tolist() if "treatments.treatment_intent_type" in clin.columns else []
            cats = [categorize_treatment_type(x) for x in tt]
            tx_rows.append({
                "patient_id": pid,
                "tx_count_rows": int(len(tt)),
                "tx_count_unique_types": int(len(set([x for x in tt if x]))),
                "tx_had_pharma": int(any(c == "pharma" for c in cats)),
                "tx_had_radiation": int(any(c == "radiation" for c in cats)),
                "tx_had_surgery": int(any(c == "surgery" for c in cats)),
                "tx_intent_any": ";".join(sorted(set([str(x) for x in intent if x]))) if intent else "",
                "tx_types_any": ";".join(sorted(set([c for c in cats if c != "other"]))) if cats else "",
            })
        else:
            tx_rows.append({
                "patient_id": pid,
                "tx_count_rows": 0,
                "tx_count_unique_types": 0,
                "tx_had_pharma": 0,
                "tx_had_radiation": 0,
                "tx_had_surgery": 0,
                "tx_intent_any": "",
                "tx_types_any": "",
            })

        # ---- Biospecimen features (tumor purity + QC) ----
        btar = bio_by_pid.get(pid)
        if not btar:
            continue
        bmembers = list_members(btar)
        sample_m = find_member(bmembers, "sample.tsv")
        slide_m = find_member(bmembers, "slide.tsv")
        analyte_m = find_member(bmembers, "analyte.tsv")

        sample = read_tsv_from_tar(btar, sample_m) if sample_m else pd.DataFrame()
        slide  = read_tsv_from_tar(btar, slide_m)  if slide_m  else pd.DataFrame()
        analyte = read_tsv_from_tar(btar, analyte_m) if analyte_m else pd.DataFrame()

        for df in [sample, slide, analyte]:
            if not df.empty:
                for col in df.columns:
                    if df[col].dtype == object:
                        df[col] = df[col].map(clean_val)

        # sample-derived counts
        bio_sample_count = int(sample.shape[0]) if not sample.empty else 0
        def has_sample_type(substr: str) -> int:
            if sample.empty or "samples.sample_type" not in sample.columns:
                return 0
            return int(sample["samples.sample_type"].fillna("").str.contains(substr, case=False).any())

        ffpe_any = 0
        if not sample.empty and "samples.is_ffpe" in sample.columns:
            ffpe_any = int(sample["samples.is_ffpe"].fillna("").astype(str).str.lower().isin({"true","1","yes"}).any())

        # join slide with sample to filter tumor tissue
        slide_tum = slide.copy()
        if not slide.empty and not sample.empty and "samples.submitter_id" in slide.columns and "samples.submitter_id" in sample.columns:
            slide_tum = slide.merge(sample[["samples.submitter_id","samples.tissue_type","samples.sample_type"]], on="samples.submitter_id", how="left")
            slide_tum = slide_tum[slide_tum["samples.tissue_type"].fillna("").str.lower().eq("tumor")]

        pct_tumor_cells_max = np.nan
        pct_tumor_nuclei_max = np.nan
        pct_necrosis_mean = np.nan
        pct_normal_cells_mean = np.nan
        pct_stromal_cells_mean = np.nan
        pct_inflam_mean = np.nan

        if not slide_tum.empty:
            if "slides.percent_tumor_cells" in slide_tum.columns:
                pct_tumor_cells_max = float(to_num(slide_tum["slides.percent_tumor_cells"]).max(skipna=True))
            if "slides.percent_tumor_nuclei" in slide_tum.columns:
                pct_tumor_nuclei_max = float(to_num(slide_tum["slides.percent_tumor_nuclei"]).max(skipna=True))
            if "slides.percent_necrosis" in slide_tum.columns:
                pct_necrosis_mean = float(to_num(slide_tum["slides.percent_necrosis"]).mean(skipna=True))
            if "slides.percent_normal_cells" in slide_tum.columns:
                pct_normal_cells_mean = float(to_num(slide_tum["slides.percent_normal_cells"]).mean(skipna=True))
            if "slides.percent_stromal_cells" in slide_tum.columns:
                pct_stromal_cells_mean = float(to_num(slide_tum["slides.percent_stromal_cells"]).mean(skipna=True))
            if "slides.percent_inflam_infiltration" in slide_tum.columns:
                pct_inflam_mean = float(to_num(slide_tum["slides.percent_inflam_infiltration"]).mean(skipna=True))

        # RNA integrity (RIN) on tumor samples
        rin_max = np.nan
        if not analyte.empty:
            analyte2 = analyte.copy()
            if "samples.submitter_id" in analyte2.columns and not sample.empty and "samples.submitter_id" in sample.columns:
                analyte2 = analyte2.merge(sample[["samples.submitter_id","samples.tissue_type"]], on="samples.submitter_id", how="left")
                analyte2 = analyte2[analyte2["samples.tissue_type"].fillna("").str.lower().eq("tumor")]
            if "analytes.rna_integrity_number" in analyte2.columns:
                rin_max = float(to_num(analyte2["analytes.rna_integrity_number"]).max(skipna=True))

        # anatomic site (if present)
        anatomic_site_any = ""
        if not sample.empty:
            for col in ["samples.anatomic_site", "samples.anatomical_site"]:
                if col in sample.columns:
                    vals = [str(x) for x in sample[col].dropna().unique().tolist() if str(x)]
                    anatomic_site_any = ";".join(sorted(vals))[:200]
                    break

        bio_rows.append({
            "patient_id": pid,
            "bio_sample_count": bio_sample_count,
            "bio_ffpe_any": ffpe_any,
            "bio_has_primary_tumor": has_sample_type("Primary Tumor"),
            "bio_has_solid_tissue_normal": has_sample_type("Solid Tissue Normal"),
            "bio_has_recurrent_tumor": has_sample_type("Recurrent Tumor"),
            "bio_has_metastatic": has_sample_type("Metastatic"),
            "bio_anatomic_site_any": anatomic_site_any,
            # NEW: slide/QC fields for Stage-2 UI credibility
            "bio_pct_tumor_cells_max": pct_tumor_cells_max,
            "bio_pct_tumor_nuclei_max": pct_tumor_nuclei_max,
            "bio_pct_necrosis_mean": pct_necrosis_mean,
            "bio_pct_normal_cells_mean": pct_normal_cells_mean,
            "bio_pct_stromal_cells_mean": pct_stromal_cells_mean,
            "bio_pct_inflam_mean": pct_inflam_mean,
            "bio_rin_max": rin_max,
        })

    # Write outputs
    df_clin = pd.DataFrame(clinical_rows).drop_duplicates(subset=["patient_id"]).sort_values("patient_id")
    df_tx = pd.DataFrame(tx_rows).drop_duplicates(subset=["patient_id"]).sort_values("patient_id")
    df_bio = pd.DataFrame(bio_rows).drop_duplicates(subset=["patient_id"]).sort_values("patient_id")

    df_clin.to_csv(out_dir / "luad_clinical_features.csv", index=False)
    df_tx.to_csv(out_dir / "luad_treatment_features.csv", index=False)
    df_bio.to_csv(out_dir / "luad_biospecimen_features.csv", index=False)

    print(f"Wrote clinical: {len(df_clin)} → {out_dir/'luad_clinical_features.csv'}")
    print(f"Wrote treatment: {len(df_tx)} → {out_dir/'luad_treatment_features.csv'}")
    print(f"Wrote biospecimen: {len(df_bio)} → {out_dir/'luad_biospecimen_features.csv'}")

if __name__ == "__main__":
    main()
