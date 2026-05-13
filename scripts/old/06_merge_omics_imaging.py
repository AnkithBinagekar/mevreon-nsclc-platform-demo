import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
omics_pfs_path = BASE_DIR / "data_out" / "luad_features.csv"
imaging_path = BASE_DIR / "data_out" / "luad_imaging_features.csv"

def main():
    omics_df = pd.read_csv(omics_pfs_path)
    img_df = pd.read_csv(imaging_path)

    merged = omics_df.merge(img_df, on="patient_id", how="inner")

    out_path = BASE_DIR / "data_out" / "luad_features_with_imaging.csv"
    merged.to_csv(out_path, index=False)
    print(f"[OK] Merged {len(merged)} patients with omics + imaging into {out_path}")

if __name__ == "__main__":
    main()
