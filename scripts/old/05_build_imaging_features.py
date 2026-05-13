import numpy as np
import SimpleITK as sitk
from pathlib import Path
import pandas as pd
from radiomics import featureextractor

BASE_DIR = Path(__file__).resolve().parents[1]
NIFTI_ROOT = BASE_DIR / "imaging_nifti"
OUT_CSV = BASE_DIR / "data_out" / "luad_imaging_features.csv"

# Configure PyRadiomics extractor once
extractor = featureextractor.RadiomicsFeatureExtractor()
# Keep it simple: some first-order + GLCM
extractor.enableAllFeatures()
# You can reduce features if needed by editing extractor settings.

def load_ct(path: Path):
    return sitk.ReadImage(str(path))

def get_numpy(image):
    arr = sitk.GetArrayFromImage(image)  # [Z, H, W], z-first
    spacing = image.GetSpacing()         # (sx, sy, sz)
    return arr, spacing

def make_body_mask(ct_arr):
    """
    Very crude: everything above -500 HU is considered 'body' (exclude air).
    """
    body = ct_arr > -500
    return body

def make_tumor_mask(ct_arr, body_mask):
    """
    Very crude 'tumor-like' segmentation:
    - Soft-tissue-ish window: [-150, 300] HU
    - intersect with body_mask
    - pick largest connected component
    """
    soft = (ct_arr > -150) & (ct_arr < 300) & body_mask

    # connected components on 3D binary mask
    import scipy.ndimage as ndi
    labeled, num = ndi.label(soft)
    if num == 0:
        return np.zeros_like(ct_arr, dtype=np.uint8)

    counts = np.bincount(labeled.ravel())
    counts[0] = 0  # ignore background
    largest_label = counts.argmax()
    tumor = (labeled == largest_label)
    return tumor.astype(np.uint8)

def compute_basic_metrics(tumor_mask, spacing):
    """
    tumor_mask: [Z,H,W] binary
    spacing: (sx,sy,sz) in mm
    """
    voxel_volume_mm3 = spacing[0] * spacing[1] * spacing[2]
    volume_mm3 = tumor_mask.sum() * voxel_volume_mm3
    volume_ml = volume_mm3 / 1000.0

    # approximate longest diameter as max distance between tumor voxels along axes
    coords = np.argwhere(tumor_mask > 0)
    if coords.shape[0] < 2:
        longest_diam_mm = 0.0
    else:
        z_min, y_min, x_min = coords.min(axis=0)
        z_max, y_max, x_max = coords.max(axis=0)
        dz = (z_max - z_min) * spacing[2]
        dy = (y_max - y_min) * spacing[1]
        dx = (x_max - x_min) * spacing[0]
        longest_diam_mm = float(np.sqrt(dx**2 + dy**2 + dz**2))

    return volume_ml, longest_diam_mm

def compute_radiomics(ct_path: Path, mask_arr, image_template):
    """
    Run PyRadiomics on given CT and binary mask.
    """
    # Convert numpy mask back to SimpleITK image aligned with ct
    mask_img = sitk.GetImageFromArray(mask_arr.astype(np.uint8))
    mask_img.CopyInformation(image_template)

    # Save temporary NIfTI (PyRadiomics prefers file paths)
    tmp_dir = ct_path.parent
    ct_tmp = tmp_dir / "ct_tmp.nii.gz"
    mask_tmp = tmp_dir / "tumor_mask_tmp.nii.gz"
    sitk.WriteImage(image_template, str(ct_tmp))
    sitk.WriteImage(mask_img, str(mask_tmp))

    result = extractor.execute(str(ct_tmp), str(mask_tmp))

    # Example: pick a few stable features
    firstorder_mean = float(result.get("original_firstorder_Mean", 0.0))
    glcm_entropy = float(result.get("original_glcm_Entropy", 0.0))

    # Clean up temp files (optional)
    ct_tmp.unlink(missing_ok=True)
    mask_tmp.unlink(missing_ok=True)

    return firstorder_mean, glcm_entropy

def process_patient(patient_dir: Path):
    ct_path = patient_dir / "ct.nii.gz"
    if not ct_path.exists():
        print(f"[WARN] No ct.nii.gz for {patient_dir.name}")
        return None

    ct_img = load_ct(ct_path)
    ct_arr, spacing = get_numpy(ct_img)

    body_mask = make_body_mask(ct_arr)
    tumor_mask = make_tumor_mask(ct_arr, body_mask)

    vol_ml, diam_mm = compute_basic_metrics(tumor_mask, spacing)
    fo_mean, glcm_ent = compute_radiomics(ct_path, tumor_mask, ct_img)

    return {
        "patient_id": patient_dir.name,
        "tumor_volume_ml": vol_ml,
        "tumor_longest_diam_mm": diam_mm,
        "rad_firstorder_mean": fo_mean,
        "rad_glcm_entropy": glcm_ent,
    }

def main():
    rows = []
    for patient_dir in sorted(NIFTI_ROOT.iterdir()):
        if patient_dir.is_dir():
            res = process_patient(patient_dir)
            if res is not None:
                rows.append(res)

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"[OK] Wrote imaging features for {len(df)} patients to {OUT_CSV}")

if __name__ == "__main__":
    main()
