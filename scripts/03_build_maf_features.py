#!/usr/bin/env python3
"""
03_build_maf_features.py

Build mutation flags and TMB proxy features from TCGA MAF files.

Inputs:
  - Directory of *.maf.gz or *.maf files (one or many cases)
Output:
  - CSV with one row per patient_id (TCGA-XX-YYYY), mutation flags + counts + tmb_mut_mb

Notes:
  - patient_id is derived from Tumor_Sample_Barcode (first 12 chars: TCGA-XX-YYYY) when present,
    otherwise from filename match.
"""
from __future__ import annotations
import argparse, gzip, os, re
from pathlib import Path
import pandas as pd
import numpy as np

NON_SYN = {
    "Missense_Mutation",
    "Nonsense_Mutation",
    "Frame_Shift_Del",
    "Frame_Shift_Ins",
    "In_Frame_Del",
    "In_Frame_Ins",
    "Splice_Site",
    "Translation_Start_Site",
    "Nonstop_Mutation",
}

DEFAULT_GENES = [
    # NSCLC/LUAD common drivers and prognostic markers
    "EGFR","KRAS","ALK","STK11","TP53","KEAP1","NFE2L2","CDKN2A",
    "SMARCA4","RB1","MET","BRAF","PIK3CA","ERBB2","ROS1","RET"
]

def _clean_str(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    if s.startswith("'"):
        s = s[1:].strip()
    if s in {"--", "NA", "N/A", ""}:
        return np.nan
    return s

def infer_patient_id_from_barcode(barcode: str | float | None) -> str | None:
    if barcode is None or pd.isna(barcode):
        return None
    s = _clean_str(barcode)
    if not s:
        return None
    # TCGA barcodes start with TCGA-XX-YYYY-...
    m = re.match(r"^(TCGA-\w\w-\w\w\w\w)", s)
    if m:
        return m.group(1)
    # sometimes submitter ids may already be patient-level
    m = re.match(r"^(TCGA-\w\w-\w\w\w\w)$", s)
    return m.group(1) if m else None

def infer_patient_id_from_filename(p: Path) -> str | None:
    # Try to find TCGA-XX-YYYY in filename
    m = re.search(r"(TCGA-\w\w-\w\w\w\w)", p.name.upper())
    return m.group(1) if m else None

def read_maf(path: Path) -> pd.DataFrame:
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt") as f:
            df = pd.read_csv(f, sep="\t", comment="#", low_memory=False)
    else:
        df = pd.read_csv(path, sep="\t", comment="#", low_memory=False)
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maf_dir", default="maf_tcga_luad", help="Directory containing .maf/.maf.gz files")
    ap.add_argument("--out", default="data_out/luad_maf_features.csv", help="Output CSV path")
    ap.add_argument("--exome_mb", type=float, default=38.0, help="Exome size (Mb) used to convert counts to mutations/Mb")
    ap.add_argument("--genes", default=",".join(DEFAULT_GENES), help="Comma-separated list of genes for mutation flags")
    args = ap.parse_args()

    maf_dir = Path(args.maf_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    genes = [g.strip().upper() for g in args.genes.split(",") if g.strip()]
    maf_files = sorted([p for p in maf_dir.glob("*.maf*") if p.is_file()])
    if not maf_files:
        raise FileNotFoundError(f"No .maf/.maf.gz files found under: {maf_dir.resolve()}")

    rows = []
    for fp in maf_files:
        df = read_maf(fp)
        if df.empty:
            continue

        # Normalize key columns
        for col in ["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode"]:
            if col in df.columns:
                df[col] = df[col].map(_clean_str)
        if "Hugo_Symbol" not in df.columns:
            raise ValueError(f"Missing Hugo_Symbol in {fp.name}")
        if "Variant_Classification" not in df.columns:
            # fallback: treat all as nonsyn unknown
            df["Variant_Classification"] = ""

        # Determine patient_id per row
        pid = None
        if "Tumor_Sample_Barcode" in df.columns:
            pid_series = df["Tumor_Sample_Barcode"].map(infer_patient_id_from_barcode)
            # if multiple patients in one maf (rare), group later; else use single
            if pid_series.notna().any():
                # keep per-row pid for grouping
                df["_patient_id"] = pid_series
            else:
                pid = infer_patient_id_from_filename(fp)
                df["_patient_id"] = pid
        else:
            pid = infer_patient_id_from_filename(fp)
            df["_patient_id"] = pid

        df = df[df["_patient_id"].notna()].copy()
        if df.empty:
            continue

        # Filter out silent mutations when classification is present
        if "Variant_Classification" in df.columns:
            df_nonsyn = df[df["Variant_Classification"].isin(NON_SYN)].copy()
        else:
            df_nonsyn = df.copy()

        # Compute per-patient features (supports multi-patient maf files)
        for pid, g in df.groupby("_patient_id"):
            g_nonsyn = df_nonsyn[df_nonsyn["_patient_id"] == pid]

            total = int(g.shape[0])
            nonsyn = int(g_nonsyn.shape[0])
            tmb_mut_mb = float(nonsyn) / float(args.exome_mb) if args.exome_mb > 0 else np.nan

            # mutation flags
            symbols = set([str(x).upper() for x in g_nonsyn["Hugo_Symbol"].dropna().tolist()])
            flags = {f"mut_{gene}": int(gene in symbols) for gene in genes}

            # key mutation summary (first match from priority list)
            priority = ["EGFR","ALK","KRAS","STK11","TP53","KEAP1","NFE2L2","CDKN2A","SMARCA4","MET","BRAF","PIK3CA","ERBB2","ROS1","RET"]
            key_gene = next((gg for gg in priority if gg in symbols), "")
            flags["key_mutation_gene"] = key_gene

            rows.append({
                "patient_id": pid,
                **flags,
                "maf_mut_count_total": total,
                "maf_mut_count_nonsyn": nonsyn,
                "tmb_proxy": nonsyn,              # keep backward-compatible
                "tmb_mut_mb": tmb_mut_mb,         # better metric for UI/model
            })

    out = pd.DataFrame(rows).drop_duplicates(subset=["patient_id"]).sort_values("patient_id")
    out.to_csv(out_path, index=False)
    print(f"Wrote {len(out)} patients → {out_path}")

if __name__ == "__main__":
    main()
