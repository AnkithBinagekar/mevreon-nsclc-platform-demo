# Mevreon NSCLC Stage-2 Demo – Runbook (TCGA-LUAD)

This patch upgrades the demo to a “Stage-2” UI:
- shows imaging radiomics + RNA (STAR counts) + mutations (MAF) + clinical/biospecimen + outcomes (PFI/OS)
- trains a small multitask model that predicts **PFS + OS survival curves**

## Folder layout (expected)

```
nsclc_demo/
  app.py
  scripts/
    01_build_luad_pfs.py
    02_build_omics_features.py
    03_build_maf_features.py
    04_parse_tcga_case_tars.py
    05_build_imaging_features.py
    06_merge_features_stage2.py
    07_train_fno_survival_stage2.py
  omics_tcga_luad/            # TCGA-XX-YYYY.star_counts.tsv
  maf_tcga_luad/              # *.maf.gz
  clinical_tcga_luad/         # clinical.case-*.tar.gz
  biospecimen_tcga_luad/      # biospecimen.case-*.tar.gz
  imaging_nifti/<patient_id>/ct.nii.gz
  data_out/
```

## Step-by-step

1) Outcomes (PFS/OS)
```bash
python scripts/01_build_luad_pfs.py
```

2) Omics features (RNA STAR counts → TPM + signatures)
```bash
python scripts/02_build_omics_features.py
```

3) Mutation flags + TMB proxy (MAF)
```bash
python scripts/03_build_maf_features.py
```

4) Clinical + biospecimen + treatment presence flags
```bash
python scripts/04_parse_tcga_case_tars.py
```

5) Imaging radiomics (your existing 05_build_imaging_features.py; use your current CT→mask approach)
```bash
python scripts/05_build_imaging_features.py
```

6) Merge everything into one table
```bash
python scripts/06_merge_features_stage2.py
```

7) Train Stage-2 survival model (PFS+OS)
```bash
python scripts/07_train_fno_survival_stage2.py
```

8) Launch the Stage-2 UI
```bash
streamlit run app.py
```

## Notes (important for VC/Pharma conversation)
- TCGA treatment fields are incomplete; the demo uses reliable “presence flags” (had surgery/radiation/pharma).
- TCGA imaging is typically non-longitudinal. The model forecasts risk by learning a **cohort-level mapping** from baseline multi-modal profiles → survival outcomes.
- For “trial-grade” forecasting (therapy what-if, response over time), you will want a dataset with:
  longitudinal imaging + therapy timestamps + outcomes.
