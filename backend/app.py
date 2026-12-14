"""FastAPI backend for ODAMMISAN YO MAYMUN?

Predictions run with onnxruntime and numpy only, so the app fits a small free
host with 512 MB of RAM. PyTorch is used only for training and for the ONNX
export, never by this server.
"""

import io
import json
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from backend.onnx_engine import CLASS_NAMES, IMAGE_SIZE, ModelLoadError, load_onnx

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
OUTPUTS = ROOT / "outputs"
METRICS_PATH = OUTPUTS / "metrics.json"

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_IMAGE_SIDE = 6000
MAX_IMAGE_PIXELS = 16_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
# Small free hosts have little RAM, so limit parallel inference.
MAX_CONCURRENT_PREDICTIONS = 2

# Pillow raises DecompressionBombError instead of allocating huge pixel buffers.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("monkey-or-human")

_state = {
    "model": None,
    "error": "Model is not loaded yet.",
}
_slots = threading.BoundedSemaphore(MAX_CONCURRENT_PREDICTIONS)


def load_state():
    """Load the ONNX model once. A bad model file must not stop the web server."""
    try:
        model = load_onnx()
    except ModelLoadError as error:
        _state.update(model=None, error=str(error))
        logger.warning("Model unavailable: %s", error)
        return
    _state.update(model=model, error=None)
    logger.info("ONNX model loaded with image size %d", model.image_size)


@asynccontextmanager
async def lifespan(_app):
    load_state()
    yield
    _state.update(model=None, error="Model is not loaded.")


app = FastAPI(title="ODAMMISAN YO MAYMUN?", version="2.0.0", lifespan=lifespan)

if FRONTEND.is_dir():
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
if OUTPUTS.is_dir():
    app.mount("/outputs", StaticFiles(directory=OUTPUTS), name="outputs")


def class_names():
    model = _state["model"]
    return list(model.class_names) if model else list(CLASS_NAMES)


def read_metrics():
    try:
        data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def open_image(raw):
    """Validate the uploaded bytes and return a decoded RGB image."""
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            if probe.format not in ALLOWED_FORMATS:
                raise HTTPException(status_code=400, detail="Upload a JPG, PNG or WEBP image.")
            width, height = probe.size
            if width < 8 or height < 8:
                raise HTTPException(status_code=400, detail="Image is too small.")
            if max(width, height) > MAX_IMAGE_SIDE or width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=400, detail="Image dimensions are too large.")
            probe.verify()
    except HTTPException:
        raise
    except Image.DecompressionBombError:
        raise HTTPException(status_code=400, detail="Image dimensions are too large.")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise HTTPException(status_code=400, detail="Could not read this image.")

    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="Could not read this image.")


async def run_prediction(file):
    model = _state["model"]
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=_state["error"] or "Model is not ready. Run: python -m backend.export_onnx",
        )

    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(status_code=400, detail="Upload a JPG, PNG or WEBP image.")

    try:
        raw = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()

    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be smaller than 8 MB.")

    image = open_image(raw)
    try:
        names = class_names()
        result = model.predict(image)
        score = result["score"]

        probabilities = {names[0]: round(1 - score, 4), names[1]: round(score, 4)}
        predicted = names[1] if score >= 0.5 else names[0]
        pixels = np.asarray(image.resize((32, 32)).convert("L")).tolist()

        return {
            "prediction": predicted,
            "probabilities": probabilities,
            "confidence": round(max(score, 1 - score), 4),
            "pixels": pixels,
            "feature_maps": model.feature_maps(result["activations"]),
            "class_names": names,
            "image_size": model.image_size,
        }
    finally:
        image.close()


@app.get("/")
def home():
    return FileResponse(FRONTEND / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": _state["model"] is not None}


@app.get("/api/status")
def status():
    model = _state["model"]
    model_ready = model is not None
    return {
        "model_ready": model_ready,
        "trained": model_ready,
        "error": None if model_ready else _state["error"],
        "device": "cpu",
        "engine": "onnxruntime",
        "image_size": model.image_size if model else IMAGE_SIZE,
        "class_names": class_names(),
        "metrics": read_metrics(),
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if not _slots.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Server is busy. Try again in a moment.")
    try:
        return await run_prediction(file)
    except HTTPException:
        raise
    except Exception:
        logger.exception("Prediction failed.")
        raise HTTPException(status_code=500, detail="The server could not read this image. Try another one.")
    finally:
        _slots.release()
