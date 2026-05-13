import SimpleITK as sitk
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DICOM_ROOT = BASE_DIR / "imaging_tcga_luad"
NIFTI_ROOT = BASE_DIR / "imaging_nifti"

def convert_patient(patient_dir: Path):
    # assumes all DICOMs in patient_dir belong to one CT series
    reader = sitk.ImageSeriesReader()
    dicom_files = reader.GetGDCMSeriesFileNames(str(patient_dir))
    if not dicom_files:
        print(f"[WARN] No DICOM series found in {patient_dir}")
        return

    reader.SetFileNames(dicom_files)
    image = reader.Execute()

    out_dir = NIFTI_ROOT / patient_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ct.nii.gz"

    sitk.WriteImage(image, str(out_path))
    print(f"[OK] {patient_dir.name}: wrote {out_path}")

def main():
    NIFTI_ROOT.mkdir(exist_ok=True)
    for patient_dir in sorted(DICOM_ROOT.iterdir()):
        if patient_dir.is_dir():
            convert_patient(patient_dir)

if __name__ == "__main__":
    main()
