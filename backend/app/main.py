import pandas as pd
import numpy as np
import torch
import math
import torch.nn as nn
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from pydantic import BaseModel
from typing import List, Dict, Optional
from neuralop.models import FNO
from fastapi.responses import FileResponse
# ==========================================
# 1. PATHS & CONFIG
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_PATH = BASE_DIR / "data_out" / "luad_features_with_imaging.csv"
CKPT_PATH = BASE_DIR / "models" / "fno_survival_stage2_pfs_os.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app_data = {}

# ==========================================
# 2. PYDANTIC SCHEMAS (React -> API Contracts)
# ==========================================
class PredictionRequest(BaseModel):
    patient_ids: List[str]
    overrides: Optional[Dict[str, float]] = None

# ==========================================
# 3. PYTORCH MODEL (From Legacy Streamlit)
# ==========================================
class Stage2SurvivalModel(nn.Module):
    def __init__(self, n_features: int, t_steps: int = 64, ctx_dim: int = 32):
        super().__init__()
        self.t_steps = int(t_steps)
        self.ctx_dim = int(ctx_dim)
        self.encoder = nn.Sequential(
            nn.Linear(n_features, 128), nn.ReLU(), nn.Dropout(0.10),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, ctx_dim),
        )
        self.fno = FNO(
            n_modes=(16,), hidden_channels=64, in_channels=ctx_dim + 1,
            out_channels=2, n_layers=4,
        )
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor, t_grid: torch.Tensor) -> torch.Tensor:
        ctx = self.encoder(x)
        B = ctx.size(0)
        T = t_grid.numel()
        ctx_seq = ctx.unsqueeze(-1).expand(B, self.ctx_dim, T)
        t_seq = t_grid.view(1, 1, T).expand(B, 1, T)
        fno_in = torch.cat([ctx_seq, t_seq], dim=1)
        y = self.fno(fno_in)
        y = y.transpose(1, 2).contiguous()
        return self.softplus(y)

# Math Helpers
def hazards_to_survival(h: np.ndarray) -> np.ndarray:
    T = h.shape[0]
    dt = 1.0 / max(1, (T - 1))
    H = np.cumsum(h) * dt
    return np.exp(-H)

def median_time_from_survival(t_days: np.ndarray, S: np.ndarray) -> float:
    if np.all(S > 0.5): return float(t_days[-1])
    idx = np.where(S <= 0.5)[0][0]
    if idx == 0: return float(t_days[0])
    t0, t1, s0, s1 = t_days[idx - 1], t_days[idx], S[idx - 1], S[idx]
    if abs(s1 - s0) < 1e-8: return float(t1)
    return float(t0 + ((0.5 - s0) / (s1 - s0)) * (t1 - t0))

# ==========================================
# 4. LIFESPAN (Boot Sequence)
# ==========================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("⏳ Booting up: Loading CSV and PyTorch Model...")
    
    
    # Load Data
    df = pd.read_csv(DATA_PATH)
    app_data["patients_df"] = df
    
    # Load Model
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    feature_cols = ckpt["feature_cols"]
    model = Stage2SurvivalModel(n_features=len(feature_cols), t_steps=int(ckpt.get("t_steps", 64))).to(DEVICE)
    
    state = ckpt["state_dict"]
    if isinstance(state, dict) and "_metadata" in state:
        state = {k: v for k, v in state.items() if k != "_metadata"}
    
    model.load_state_dict(state, strict=False)
    model.eval()
    
    app_data["model"] = model
    app_data["ckpt"] = ckpt
    
    print(f"✅ Boot complete! Running on {DEVICE.upper()}.")
    yield
    app_data.clear()

app = FastAPI(title="Mevreon NSCLC API", version="1.0", lifespan=lifespan)
# Allow React to communicate with FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allow ANY port during local development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# ==========================================
# 5. ENDPOINTS
# ==========================================
import pandas as pd
import torch
import math

@app.get("/api/patients")
def get_all_patients():
    """Returns a summary list of all patients with their observed clinical data."""
    # 1. Load the CSV
    csv_path = BASE_DIR / "data_out" / "luad_features_with_imaging.csv"
    df = pd.read_csv(csv_path)
    
    # 2. Load the checkpoint to get the Train/Val split
    ckpt_path = BASE_DIR / "models" / "fno_survival_stage2_pfs_os.pt"
    # Older torch versions don't have weights_only arg, safe fallback
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        
    train_ids = ckpt.get("train_patient_ids", [])
    val_ids = ckpt.get("val_patient_ids", [])

    # 3. Build the rich patient list
    patients_list = []
    for _, row in df.iterrows():
        pid = str(row["patient_id"])
        
        # Determine Split
        if pid in val_ids:
            split = "VAL"
        elif pid in train_ids:
            split = "TRAIN"
        else:
            split = "UNLABELED"
            
        # Safely extract numbers (handling Pandas NaNs so JSON doesn't crash)
        pfi_days = row.get("pfi_days", 0)
        pfi_event = row.get("pfi_event", 0)
        os_days = row.get("os_days", 0)
        os_event = row.get("os_event", 0)

        patients_list.append({
            "id": pid,
            "split": split,
            "pfi_days": int(pfi_days) if not math.isnan(pfi_days) else None,
            "pfi_event": int(pfi_event) if not math.isnan(pfi_event) else None,
            "os_days": int(os_days) if not math.isnan(os_days) else None,
            "os_event": int(os_event) if not math.isnan(os_event) else None,
        })

    return {"patients": patients_list}

@app.get("/api/patients/{patient_id}")
def get_patient_details(patient_id: str):
    df = app_data["patients_df"]
    patient_data = df[df["patient_id"] == patient_id]
    if patient_data.empty: raise HTTPException(status_code=404, detail="Patient not found.")
    
    # 1. Convert to a standard Python dictionary first (escaping Pandas)
    raw_dict = patient_data.iloc[0].to_dict()
    
    # 2. Use a native Python comprehension to scrub the NaNs
    clean_dict = {
        k: (None if pd.isna(v) else v) 
        for k, v in raw_dict.items()
    }

    return clean_dict

@app.post("/api/predict/survival")
def predict_survival(req: PredictionRequest):
    """Runs the FNO PyTorch model and returns Plotly-ready coordinates."""
    df = app_data["patients_df"]
    model = app_data["model"]
    ckpt = app_data["ckpt"]
    
    feature_cols = ckpt["feature_cols"]
    t_steps = int(ckpt.get("t_steps", 64))
    tmax_pfs = float(ckpt.get("tmax_pfs", 2000.0))
    tmax_os = float(ckpt.get("tmax_os", 4000.0))
    
    results = []
    
    for pid in req.patient_ids:
        patient_data = df[df["patient_id"] == pid]
        if patient_data.empty: continue
        
        row = patient_data.iloc[0].copy()
        
        # Apply what-if scenarios if provided
        if req.overrides:
            for k, v in req.overrides.items():
                if k in row.index: row[k] = v
                
        # Prep tensor
        x = row.reindex(feature_cols)
        x = pd.to_numeric(x, errors="coerce").fillna(0.0).values.astype(np.float32)
        
        # FIX: Prevent division by zero and scrub any hidden NaNs
        sd = ckpt["sd"].reshape(-1)
        x = (x - ckpt["mu"].reshape(-1)) / (sd + 1e-8)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        
        x_t = torch.from_numpy(x).unsqueeze(0).to(DEVICE)
        t_grid = torch.linspace(0, 1, t_steps, device=DEVICE)
        
        # Inference
        with torch.no_grad():
            haz = model(x_t, t_grid).squeeze(0).cpu().numpy()
            
        S_pfs = hazards_to_survival(haz[:, 0])
        S_os = hazards_to_survival(haz[:, 1])
        t_days_pfs = np.linspace(0, tmax_pfs, t_steps)
        t_days_os = np.linspace(0, tmax_os, t_steps)
        
        med_pfs = median_time_from_survival(t_days_pfs, S_pfs)
        med_os = median_time_from_survival(t_days_os, S_os)
        
        results.append({
            "patient_id": pid,
            "median_pfs_days": med_pfs if not math.isnan(med_pfs) else None,
            "median_os_days": med_os if not math.isnan(med_os) else None,
            "plot_data": {
                "pfs_time": t_days_pfs.tolist(),
                # FIX: Scrub the final graph arrays before converting to JSON lists
                "pfs_survival": np.nan_to_num(S_pfs, nan=0.0).tolist(),
                "os_time": t_days_os.tolist(),
                "os_survival": np.nan_to_num(S_os, nan=0.0).tolist()
            }
        })
        
    return {"predictions": results}

@app.get("/api/patients/{patient_id}/imaging")
def get_patient_imaging(patient_id: str):
    """Serves the raw NIfTI 3D medical imaging file."""
    # Point directly to your imaging_nifti folder
    nifti_path = BASE_DIR / "imaging_nifti" / patient_id / "ct.nii.gz"
    
    if not nifti_path.exists():
        raise HTTPException(status_code=404, detail="Imaging data not found.")
        
    return FileResponse(
        path=nifti_path, 
        media_type="application/gzip", 
        filename=f"{patient_id}_ct.nii.gz"
    )