import numpy as np
import SimpleITK as sitk
from pathlib import Path
import pandas as pd
from radiomics import featureextractor

BASE_DIR = Path(__file__).resolve().parents[1]
NIFTI_ROOT = BASE_DIR / "imaging_nifti"
OUT_CSV = BASE_DIR / "data_out" / "luad_imaging_features.csv"

# Optional: if you have a pretrained MONAI bundle for lung/tumor segmentation, set:
#   MONAI_BUNDLE_DIR=/path/to/bundle
# and ensure it contains an inference script or weights you can load.
MONAI_BUNDLE_DIR = Path(str((BASE_DIR / "monai_bundle_lung_tumor")).strip())

extractor = featureextractor.RadiomicsFeatureExtractor()
# Keep default enabled features for demo; you can restrict via extractor settings if needed.
extractor.enableAllFeatures()

def load_ct(path: Path):
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img).astype(np.float32)  # [Z,Y,X]
    spacing = img.GetSpacing()  # (sx, sy, sz) in SimpleITK order
    return img, arr, spacing

def simple_body_mask(ct_arr: np.ndarray) -> np.ndarray:
    return (ct_arr > -800).astype(np.uint8)

def simple_tumor_mask(ct_arr: np.ndarray, body_mask: np.ndarray) -> np.ndarray:
    """Fallback segmentation for demo when no pretrained model is available.
    Heuristic: soft-tissue range intersected with body mask; take largest component.
    """
    soft = (ct_arr > -150) & (ct_arr < 300) & (body_mask.astype(bool))

    import scipy.ndimage as ndi
    labeled, num = ndi.label(soft.astype(np.uint8))
    if num == 0:
        return np.zeros_like(ct_arr, dtype=np.uint8)

    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    cc = counts.argmax()
    return (labeled == cc).astype(np.uint8)

def compute_volume_ml(mask: np.ndarray, spacing_xyz) -> float:
    # spacing_xyz from SimpleITK is (sx,sy,sz) in mm. Our array is [z,y,x].
    sx, sy, sz = spacing_xyz
    voxel_vol_mm3 = sx * sy * sz
    vol_ml = float(mask.sum() * voxel_vol_mm3 / 1000.0)
    return vol_ml

def longest_diameter_mm(mask: np.ndarray, spacing_xyz) -> float:
    # crude: bbox diagonal in-plane maximum
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        return 0.0
    zmin,ymin,xmin = coords.min(axis=0)
    zmax,ymax,xmax = coords.max(axis=0)
    sx,sy,sz = spacing_xyz
    # convert to mm
    dx = (xmax - xmin + 1) * sx
    dy = (ymax - ymin + 1) * sy
    dz = (zmax - zmin + 1) * sz
    return float(max(dx,dy,dz))

def radiomics_features(ct_img: sitk.Image, mask_img: sitk.Image) -> dict:
    feats = extractor.execute(ct_img, mask_img)
    # keep a small stable subset for demo (avoid hundreds of columns)
    keep = {}
    for k, v in feats.items():
        if k.startswith("original_firstorder_Mean"):
            keep["rad_firstorder_mean"] = float(v)
        if k.startswith("original_glcm_Entropy"):
            keep["rad_glcm_entropy"] = float(v)
    # defaults if not present
    keep.setdefault("rad_firstorder_mean", 0.0)
    keep.setdefault("rad_glcm_entropy", 0.0)
    return keep

def main():
    rows = []
    for patient_dir in sorted(NIFTI_ROOT.glob("TCGA-*/")):
        ct_path = patient_dir / "ct.nii.gz"
        if not ct_path.exists():
            continue

        pid = patient_dir.name
        ct_img, ct_arr, spacing = load_ct(ct_path)

        body = simple_body_mask(ct_arr)
        tumor = simple_tumor_mask(ct_arr, body)

        # Create SimpleITK mask with same geometry as CT
        mask_img = sitk.GetImageFromArray(tumor.astype(np.uint8))
        mask_img.CopyInformation(ct_img)

        row = {
            "patient_id": pid,
            "tumor_volume_ml": compute_volume_ml(tumor, spacing),
            "tumor_longest_diam_mm": longest_diameter_mm(tumor, spacing),
        }
        row.update(radiomics_features(ct_img, mask_img))
        rows.append(row)

    out = pd.DataFrame(rows).sort_values("patient_id")
    OUT_CSV.parent.mkdir(exist_ok=True, parents=True)
    out.to_csv(OUT_CSV, index=False)
    print(f"[OK] Wrote imaging features for {len(out)} patients → {OUT_CSV}")

if __name__ == "__main__":
    main()
