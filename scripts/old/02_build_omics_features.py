import pandas as pd
import gzip
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
OMICS_DIR = BASE_DIR / "omics_tcga_luad"

# Minimal example: pick a few well-known genes or markers.
GENES_OF_INTEREST = [
    "EGFR", "KRAS", "ALK", "STK11", "TP53",
    "CD274",   # PD-L1
    "MYC", "CDKN2A"
]


def parse_one_file(path: Path) -> dict:
    
    df = pd.read_csv(path, sep="\t", comment="#")

    # 1) Which column holds the gene symbol?
    if "gene_name" in df.columns:
        name_col = "gene_name"
    elif "Hugo_Symbol" in df.columns:
        name_col = "Hugo_Symbol"
    else:
        # fallback: assume first column is some kind of gene identifier
        name_col = df.columns[0]

    # 2) Auto-detect a numeric expression column (exclude id/name columns)
    candidate_numeric_cols = []
    for c in df.columns:
        if c in [name_col, "gene_id"]:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            candidate_numeric_cols.append(c)

    if not candidate_numeric_cols:
        raise ValueError(
            f"No numeric expression columns found in {path.name}. "
            f"Columns: {list(df.columns)}"
        )

    # Simple choice: take the *first* numeric column as expression
    ##value_col = candidate_numeric_cols[0]
    value_col = "tpm_unstranded"

    gene_map = df.set_index(name_col)[value_col]

    def get_expression(symbol: str) -> float:
        val = gene_map.get(symbol)
        if pd.isna(val):
            return 0.0
        return float(val)

    features = {f"{gene_name}_expr": get_expression(gene_name) for gene_name in GENES_OF_INTEREST}

    # Filename should start with TCGA barcode, e.g. "TCGA-50-5946.star_counts.tsv"
    sample_name = path.name.split(".")[0]
    features["sample_id"] = sample_name
    features["patient_id"] = sample_name[:12]
    return features


def main():
    rows = []
    for f in OMICS_DIR.glob("*.tsv"):
        rows.append(parse_one_file(f))

    expr_df = pd.DataFrame(rows)
    # Aggregate to patient level (mean across multiple samples if present)
    by_patient = (
        expr_df
        .groupby("patient_id")[[c for c in expr_df.columns if c.endswith("_expr")]]
        .mean()
        .reset_index()
    )

    # Join with PFS table
    pfs_df = pd.read_csv(BASE_DIR / "data_out" / "luad_pfs.csv")
    merged = by_patient.merge(pfs_df, on="patient_id", how="inner")

    out_path = BASE_DIR / "data_out" / "luad_features.csv"
    merged.to_csv(out_path, index=False)
    print(f"Wrote {len(merged)} rows to {out_path}")

if __name__ == "__main__":
    main()
