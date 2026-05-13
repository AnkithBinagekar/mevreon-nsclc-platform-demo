import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

def main():
    cdr_path = BASE_DIR / "TCGA-CDR-SupplementalTableS1.xlsx"
    df = pd.read_excel(cdr_path)

    # Filter to LUAD patients
    df = df[df["type"] == "LUAD"].copy()

    # Keep key columns (check exact names once; adjust if needed)
    df = df.rename(columns={
        "bcr_patient_barcode": "patient_id",
        "PFI.time": "pfi_days",
        "PFI": "pfi_event",
        "OS.time": "os_days",
        "OS": "os_event",
    })

    cols = ["patient_id", "pfi_days", "pfi_event", "os_days", "os_event"]
    df = df[cols]

    out_path = BASE_DIR / "data_out" / "luad_pfs.csv"
    out_path.parent.mkdir(exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} LUAD rows to {out_path}")

if __name__ == "__main__":
    main()
