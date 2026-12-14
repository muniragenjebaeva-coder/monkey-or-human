"""ONNX inference for the CNN.

Predictions run with onnxruntime and numpy only. PyTorch is used by training and
by backend/export_onnx.py, so the web process stays small enough for a free host
with 512 MB of RAM.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "monkey_human.onnx"
META_PATH = ROOT / "models" / "monkey_human.meta.json"

IMAGE_SIZE = 96
CLASS_NAMES = ["human", "monkey"]
CLASS_TO_IDX = {name: index for index, name in enumerate(CLASS_NAMES)}
NORMALIZE_MEAN = (0.5, 0.5, 0.5)
NORMALIZE_STD = (0.5, 0.5, 0.5)
FEATURE_MAP_COUNT = 8

# Pillow 10 moved the resampling names; support both spellings.
RESAMPLE = getattr(Image, "Resampling", Image).BILINEAR


class ModelLoadError(RuntimeError):
    """The ONNX model is missing, unreadable or does not match this app."""


def normalize_map(array):
    """Scale one feature map to 0..255 for the pixel canvas."""
    array = np.asarray(array, dtype=np.float32)
    low, high = float(array.min()), float(array.max())
    return ((array - low) / (high - low + 1e-8) * 255).astype(np.uint8)


class OnnxModel:
    def __init__(self, session, meta):
        self.session = session
        self.meta = meta
        self.image_size = int(meta.get("image_size", IMAGE_SIZE))

        names = meta.get("class_names")
        if isinstance(names, list) and len(names) == len(CLASS_NAMES):
            self.class_names = [str(name) for name in names]
        else:
            self.class_names = list(CLASS_NAMES)

        normalize = meta.get("normalize") or {}
        self._mean = np.asarray(normalize.get("mean", NORMALIZE_MEAN), dtype=np.float32).reshape(1, 3, 1, 1)
        self._std = np.asarray(normalize.get("std", NORMALIZE_STD), dtype=np.float32).reshape(1, 3, 1, 1)

    def preprocess(self, image):
        """Same input as training: resize, scale to 0..1, normalize to -1..1."""
        resized = image.resize((self.image_size, self.image_size), RESAMPLE)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        array = array.transpose(2, 0, 1)[np.newaxis, :, :, :]
        return (array - self._mean) / self._std

    def predict(self, image):
        tensor = self.preprocess(image)
        logits, activations = self.session.run(["logits", "acts"], {"input": tensor})
        logit = float(np.ravel(logits)[0])
        score = 1.0 / (1.0 + float(np.exp(-logit)))
        return {"logit": logit, "score": score, "activations": activations}

    def feature_maps(self, activations, count=FEATURE_MAP_COUNT):
        maps = np.asarray(activations, dtype=np.float32)[0][:count]
        return [normalize_map(item).tolist() for item in maps]


def load_onnx(path=None, meta_path=None):
    """Load the ONNX model and its metadata.

    Raises ModelLoadError with a short, user-safe message. The message never
    contains a local filesystem path, because it is shown in the API response.
    """
    try:
        import onnxruntime as ort
    except ImportError:
        raise ModelLoadError("onnxruntime is not installed. Run: pip install -r requirements-web.txt")

    model_path = Path(path) if path else MODEL_PATH
    meta_file = Path(meta_path) if meta_path else META_PATH

    if not model_path.is_file():
        raise ModelLoadError("Model file is missing. Run: python -m backend.export_onnx")
    if not meta_file.is_file():
        raise ModelLoadError("Model metadata is missing. Run: python -m backend.export_onnx")

    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ModelLoadError("Model metadata is unreadable. Run: python -m backend.export_onnx")
    if not isinstance(meta, dict):
        raise ModelLoadError("Model metadata format is not supported. Run: python -m backend.export_onnx")

    options = ort.SessionOptions()
    # The free host gives a small CPU share, so keep the work on one thread.
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3

    try:
        session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
    except Exception:
        raise ModelLoadError("Model file is unreadable. Run: python -m backend.export_onnx")

    inputs = {item.name for item in session.get_inputs()}
    outputs = {item.name for item in session.get_outputs()}
    if "input" not in inputs or not {"logits", "acts"} <= outputs:
        raise ModelLoadError("Model file does not match this app. Run: python -m backend.export_onnx")

    return OnnxModel(session, meta)
