"""
dashboard-api/main.py
---------------------
FastAPI service for the Peptic Ulcer Detection system.

It serves the ensemble described in the thesis / research notebook:
ResNet50 + VGG16 + EfficientNetV2B2 (frozen ImageNet backbones + common head),
fused by probability averaging, plus two production safeguards:
an out-of-distribution gate and Grad-CAM explanations.

Endpoints
  GET  /health              service + model status
  GET  /model-info          architectures, training config, strategies
  GET  /metrics             real evaluation results (artifacts/metrics.json)
  GET  /samples             bundled demo images (real test-split frames + non-endoscopic controls)
  GET  /samples/{file}      serve one sample image
  GET  /pipeline-stages     ordered description of the inference pipeline
  POST /predict             analyse an uploaded image

Run:  uvicorn main:app --port 8000      (from the dashboard-api/ folder)
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

API_DIR = Path(__file__).resolve().parent
REPO_ROOT = API_DIR.parent
ARTIFACTS = REPO_ROOT / "artifacts"
SAMPLES_DIR = API_DIR / "samples"
sys.path.insert(0, str(REPO_ROOT))

from ml.engine import BACKBONES, ENSEMBLES, Engine  # noqa: E402

log = logging.getLogger("pud-api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")

MAX_UPLOAD_MB = 15
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff"}
STATE: dict = {"engine": None, "error": None, "started": None, "requests": 0}


@asynccontextmanager
async def lifespan(_: FastAPI):
    t = time.perf_counter()
    try:
        STATE["engine"] = Engine(ARTIFACTS)
        eng = STATE["engine"]
        # warm-up: first ONNX Runtime call allocates memory / picks kernels
        if eng.ready() and (SAMPLES_DIR / "samples.json").exists():
            first = json.loads((SAMPLES_DIR / "samples.json").read_text())["samples"][0]["file"]
            eng.analyze((SAMPLES_DIR / first).read_bytes(), explain=False)
        log.info("Models ready: %s (%.1fs)", list(eng.sessions), time.perf_counter() - t)
    except Exception as exc:                     # keep serving /health with a clear error
        STATE["error"] = f"{type(exc).__name__}: {exc}"
        log.exception("Model loading failed")
    STATE["started"] = time.time()
    yield


app = FastAPI(
    title="AntraLens API",
    description="Ensemble CNN classification of endoscopic images (normal vs. ulcer-bearing abnormal mucosa)",
    version="3.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    # ALLOWED_ORIGINS: comma-separated list of deployed frontend URLs
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173"]
    + [o.strip().rstrip("/") for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)


def engine() -> Engine:
    if STATE["engine"] is None or not STATE["engine"].sessions:
        raise HTTPException(503, detail={
            "error": "models_unavailable",
            "message": STATE["error"] or "No model artefacts found in artifacts/. Run `python -m ml.run_pipeline`.",
        })
    return STATE["engine"]


def _metrics() -> dict:
    p = ARTIFACTS / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}


# ═════════════════════════════════════════════════════════════════════════════
@app.get("/health")
def health():
    eng = STATE["engine"]
    import onnxruntime
    return {
        "status": "ok" if eng and eng.ready() else "degraded",
        "models_loaded": list(eng.sessions) if eng else [],
        "artifact_status": eng.onnx_status if eng else {},
        "ood_gate": bool(eng and eng.ood),
        "runtime": f"ONNX Runtime {onnxruntime.__version__} (CPU)",
        "uptime_s": round(time.time() - STATE["started"]) if STATE["started"] else 0,
        "requests_served": STATE["requests"],
        "error": STATE["error"],
    }


@app.get("/model-info")
def model_info():
    eng = engine()
    m = _metrics()
    cfg = m.get("config", {})
    backbones = []
    for k, display in BACKBONES.items():
        if k not in eng.sessions:
            continue
        sess = eng.sessions[k]
        out_shape = sess.get_outputs()[0].shape
        head = eng.heads[k]
        backbones.append({
            "id": k, "display": display,
            "feature_map": out_shape[1:],
            "feature_dim": int(head.w1.shape[0]),
            "head_params": int(head.w1.size + head.b1.size + head.w2.size + head.b2.size + 4 * head.gamma.size),
            "learning_rate": cfg.get("learning_rates", {}).get(k),
            "in_triple_ensemble": k in ENSEMBLES["triple"]["weights"],
            "load_ms": eng.load_ms.get(k),
        })
    return {
        "task": "Binary classification of endoscopic images: normal vs abnormal (peptic-ulcer-bearing mucosa)",
        "positive_class": "abnormal",
        "input": "260 × 260 × 3 RGB, raw [0-255] (bilinear resize, as in training)",
        "head": "GAP → BatchNorm → Dropout 0.30 → Dense 256 ReLU → Dropout 0.25 → Dense 1 sigmoid",
        "training": cfg,
        "backbones": backbones,
        "strategies": [{"id": k, **{kk: vv for kk, vv in v.items()}} for k, v in eng.available_strategies().items()],
        "default_strategy": "triple",
        "decision_threshold": 0.5,
        "ood": {"enabled": bool(eng.ood), "threshold": eng.ood.threshold if eng.ood else None},
    }


@app.get("/metrics")
def metrics():
    m = _metrics()
    if not m:
        raise HTTPException(404, detail="metrics.json not found – run `python -m ml.evaluate`.")
    return m


@app.get("/samples")
def samples():
    p = SAMPLES_DIR / "samples.json"
    if not p.exists():
        return {"samples": []}
    return json.loads(p.read_text())


@app.get("/samples/{filename}")
def sample_file(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(400, "Invalid filename")
    f = SAMPLES_DIR / filename
    if not f.exists():
        raise HTTPException(404, "Sample not found")
    return FileResponse(f)


@app.get("/pipeline-stages")
def pipeline_stages():
    return {"stages": [
        {"id": 1, "name": "Upload & validation", "desc": "MIME / size check, decode with Pillow, EXIF orientation fix, alpha flattening."},
        {"id": 2, "name": "Quality checks", "desc": "Resolution, exposure and Laplacian sharpness are measured and surfaced as warnings."},
        {"id": 3, "name": "Resize 260×260", "desc": "Bilinear resize without normalisation — identical to tf.keras image_dataset_from_directory used in training."},
        {"id": 4, "name": "Backbone feature extraction", "desc": "Frozen ImageNet ResNet50, VGG16 and EfficientNetV2B2 run in ONNX Runtime and return their last convolutional feature maps."},
        {"id": 5, "name": "Classification heads", "desc": "Per model: Global Average Pooling → BatchNorm → Dense(256, ReLU) → Dense(1, sigmoid) gives P(abnormal)."},
        {"id": 6, "name": "Out-of-distribution gate", "desc": "Two checks on the ResNet50 embedding: a logistic-regression endoscopy detector (trained against 1,000 natural images) and a Mahalanobis novelty score vs. the training classes. Non-endoscopic inputs are rejected instead of being force-classified."},
        {"id": 7, "name": "Ensemble fusion", "desc": "Weighted average of member probabilities (triple: 1/3 each; weighted: 0.7/0.3; simple: 0.5/0.5)."},
        {"id": 8, "name": "Decision", "desc": "Fused P(abnormal) ≥ threshold (default 0.5) → abnormal. Agreement between members is reported as an uncertainty signal."},
        {"id": 9, "name": "Grad-CAM explanation", "desc": "Class-activation maps for each member, computed analytically through the head, averaged with the ensemble weights and overlaid on the image."},
    ]}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    strategy: str = Form("triple"),
    threshold: float = Form(0.5),
    explain: str = Form("true"),
    enforce_ood: str = Form("true"),
):
    eng = engine()
    explain_b = str(explain).strip().lower() not in {"false", "0", "no", "off"}
    enforce_b = str(enforce_ood).strip().lower() not in {"false", "0", "no", "off"}
    if file.content_type and file.content_type not in ALLOWED_TYPES and not file.content_type.startswith("image/"):
        raise HTTPException(415, detail=f"Unsupported file type '{file.content_type}'. Upload a JPG/PNG/WEBP/BMP image.")
    if not 0.05 <= threshold <= 0.95:
        raise HTTPException(422, detail="threshold must be between 0.05 and 0.95")
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, detail=f"File larger than {MAX_UPLOAD_MB} MB")
    try:
        result = eng.analyze(data, strategy=strategy, threshold=threshold, explain=explain_b, enforce_ood=enforce_b)
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc))
    except Exception as exc:
        log.exception("inference failed")
        name = type(exc).__name__
        if name in ("UnidentifiedImageError", "DecompressionBombError"):
            raise HTTPException(400, detail="The file could not be decoded as an image.")
        raise HTTPException(500, detail=f"Inference failed: {name}")
    STATE["requests"] += 1
    result["filename"] = file.filename
    log.info("predict %s -> %s p=%.3f (%s ms)", file.filename, result["verdict"], result["p_abnormal"], result["total_ms"])
    return result
