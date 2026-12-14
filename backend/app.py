"""FastAPI backend for ODAMMISAN YO MAYMUN?"""

import io
import json
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from backend.model import (
    CLASS_NAMES,
    IMAGE_SIZE,
    ModelLoadError,
    eval_transform,
    last_conv_layer,
    load_model,
)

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
    "checkpoint": None,
    "device": "cpu",
    "transform": eval_transform(),
    "error": "Model is not loaded yet.",
}
_slots = threading.BoundedSemaphore(MAX_CONCURRENT_PREDICTIONS)


def load_state():
    """Load the model once. A bad checkpoint must not stop the web server."""
    try:
        model, checkpoint, device = load_model()
    except ModelLoadError as error:
        _state.update(model=None, checkpoint=None, device="cpu", error=str(error))
        logger.warning("Model unavailable: %s", error)
        return
    image_size = int(checkpoint.get("image_size", IMAGE_SIZE))
    _state.update(
        model=model,
        checkpoint=checkpoint,
        device=device,
        transform=eval_transform(image_size),
        error=None,
    )
    logger.info("Model loaded on %s with image size %d", device, image_size)


@asynccontextmanager
async def lifespan(_app):
    load_state()
    yield
    _state.update(model=None, checkpoint=None, error="Model is not loaded.")


app = FastAPI(title="ODAMMISAN YO MAYMUN?", version="1.1.0", lifespan=lifespan)

if FRONTEND.is_dir():
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
if OUTPUTS.is_dir():
    app.mount("/outputs", StaticFiles(directory=OUTPUTS), name="outputs")


def class_names():
    checkpoint = _state["checkpoint"] or {}
    names = checkpoint.get("class_names")
    if isinstance(names, list) and len(names) == len(CLASS_NAMES):
        return [str(name) for name in names]
    return list(CLASS_NAMES)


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


def normalize_map(array):
    array = np.asarray(array, dtype=np.float32)
    low, high = float(array.min()), float(array.max())
    return ((array - low) / (high - low + 1e-8) * 255).astype(np.uint8)


def gradcam(model, x):
    """Return (heatmap, feature_maps) for the predicted class, or (None, None).

    Hooks are always removed, also when inference fails.
    """
    layer = last_conv_layer(model)
    if layer is None:
        return None, None

    activations, gradients, handles = {}, {}, []
    try:
        handles.append(layer.register_forward_hook(
            lambda _module, _inputs, output: activations.update(value=output)))
        handles.append(layer.register_full_backward_hook(
            lambda _module, _grad_input, grad_output: gradients.update(value=grad_output[0])))

        with torch.enable_grad():
            inputs = x.detach().clone().requires_grad_(True)
            logit = model(inputs).reshape(-1)[0]
            # Positive class is index 1, so a negative logit means "human".
            target = logit if float(logit) >= 0 else -logit
            model.zero_grad(set_to_none=True)
            target.backward()

            acts = activations.get("value")
            grads = gradients.get("value")
            if acts is None or grads is None:
                return None, None
            weights = grads.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * acts).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
            cam = cam.detach().cpu().numpy()
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            maps = acts[0, :8].detach().cpu().numpy()

        heatmap = (cam * 255).astype(np.uint8).tolist()
        feature_maps = [normalize_map(item).tolist() for item in maps]
        return heatmap, feature_maps
    finally:
        for handle in handles:
            handle.remove()
        model.zero_grad(set_to_none=True)
        activations.clear()
        gradients.clear()


async def run_prediction(file):
    model = _state["model"]
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=_state["error"] or "Model is not ready. Run: python -m backend.train",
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
    tensor = None
    try:
        tensor = _state["transform"](image).unsqueeze(0).to(_state["device"])
        with torch.no_grad():
            logit = model(tensor).reshape(-1)[0]
            score = float(torch.sigmoid(logit))

        names = class_names()
        probabilities = {names[0]: round(1 - score, 4), names[1]: round(score, 4)}
        predicted = names[1] if score >= 0.5 else names[0]

        heatmap, feature_maps = None, None
        try:
            heatmap, feature_maps = gradcam(model, tensor)
        except Exception:
            logger.exception("Grad-CAM failed, returning the classification only.")

        pixels = np.asarray(image.resize((32, 32)).convert("L")).tolist()
        response = {
            "prediction": predicted,
            "probabilities": probabilities,
            "confidence": round(max(score, 1 - score), 4),
            "pixels": pixels,
            "gradcam": heatmap,
            "feature_maps": feature_maps,
            "class_names": names,
            "image_size": int((_state["checkpoint"] or {}).get("image_size", IMAGE_SIZE)),
        }
        if heatmap is None:
            response["warning"] = "The Grad-CAM explanation is not available for this image."
        return response
    finally:
        image.close()
        del tensor


@app.get("/")
def home():
    return FileResponse(FRONTEND / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": _state["model"] is not None}


@app.get("/api/status")
def status():
    checkpoint = _state["checkpoint"] or {}
    model_ready = _state["model"] is not None
    return {
        "model_ready": model_ready,
        "trained": model_ready,
        "error": None if model_ready else _state["error"],
        "device": _state["device"],
        "image_size": int(checkpoint.get("image_size", IMAGE_SIZE)),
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
