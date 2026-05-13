import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
OMICS_DIR = BASE_DIR / "omics_tcga_luad"
OUT_CSV = BASE_DIR / "data_out" / "luad_omics_features.csv"

# Genes we want to show in the demo UI (small, interpretable set)
GENES_OF_INTEREST = [
    "EGFR","KRAS","ALK","STK11","TP53",
    "CD274",  # PD-L1
    "MKI67","VIM","VEGFA","IFNG","HIF1A",
    "MYC","CDKN2A"
]

# Small signature gene-sets (kept intentionally small for robustness in demo)
SIGNATURES = {
    "sig_proliferation": ["MKI67","MYC","TOP2A","MCM2","MCM6"],
    "sig_emt_invasion": ["VIM","SNAI1","SNAI2","ZEB1","MMP9"],
    "sig_angiogenesis": ["VEGFA","KDR","ANGPT2","PDGFB"],
    "sig_immune_ifn": ["IFNG","CXCL9","CXCL10","GZMB","PRF1"],
    "sig_hypoxia": ["HIF1A","CA9","SLC2A1","VEGFA"],
}

def read_star_counts_tsv(path: Path) -> pd.DataFrame:
    # GDC STAR gene counts usually include a commented metadata line; skip it.
    df = pd.read_csv(path, sep="\t", comment="#", low_memory=False)
    # Filter out STAR summary rows (N_unmapped, etc.)
    df = df[df["gene_name"].notna()].copy()
    return df

def pick_expression_col(df: pd.DataFrame) -> str:
    # Prefer TPM for cross-sample comparability. Fall back to fpkm if needed.
    for col in ["tpm_unstranded", "fpkm_unstranded", "fpkm_uq_unstranded", "unstranded"]:
        if col in df.columns:
            return col
    raise ValueError(f"Could not find an expression column in STAR counts. Columns: {list(df.columns)}")

def signature_score(gene_to_val: dict, genes: list) -> float:
    vals = []
    for g in genes:
        v = gene_to_val.get(g)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        vals.append(float(v))
    if not vals:
        return 0.0
    # log1p compresses scale and makes scores more stable in small demo datasets
    vals = np.log1p(np.array(vals, dtype=float))
    return float(vals.mean())

def parse_one_file(path: Path) -> dict:
    # Expect filenames like: TCGA-38-4625.star_counts.tsv
    patient_id = path.name.split(".")[0]
    df = read_star_counts_tsv(path)
    expr_col = pick_expression_col(df)

    # Build map gene -> expression
    sub = df[["gene_name", expr_col]].dropna()
    gene_to_val = dict(zip(sub["gene_name"].astype(str), sub[expr_col].astype(float)))

    row = {"patient_id": patient_id, "omics_expr_col": expr_col}

    # Single-gene expression features (raw)
    for g in GENES_OF_INTEREST:
        row[f"{g}_expr"] = float(gene_to_val.get(g, 0.0))

    # Signature scores (mean log1p(TPM) over gene-set)
    for sig, genes in SIGNATURES.items():
        row[sig] = signature_score(gene_to_val, genes)

    return row

def main():
    OMICS_DIR.mkdir(exist_ok=True, parents=True)
    rows = []
    for p in sorted(OMICS_DIR.glob("TCGA-*.star_counts.tsv")):
        try:
            rows.append(parse_one_file(p))
        except Exception as e:
            print(f"[WARN] Failed to parse {p.name}: {e}")

    if not rows:
        raise SystemExit(f"No STAR count TSVs found in {OMICS_DIR}. Expected filenames like TCGA-XX-YYYY.star_counts.tsv")

    out = pd.DataFrame(rows).sort_values("patient_id")
    OUT_CSV.parent.mkdir(exist_ok=True, parents=True)
    out.to_csv(OUT_CSV, index=False)
    print(f"[OK] Wrote omics features for {len(out)} patients → {OUT_CSV}")

if __name__ == "__main__":
    main()
