"""Export the trained checkpoint to ONNX and write its metadata.

Run: python -m backend.export_onnx

The web server reads models/monkey_human.onnx and models/monkey_human.meta.json
with onnxruntime only, so it never needs PyTorch. The export also checks that the
ONNX predictions match PyTorch and the saved test metrics.
"""

import json
from pathlib import Path

import torch

from backend.model import CLASS_NAMES, IMAGE_SIZE, eval_transform, load_model

ROOT = Path(__file__).resolve().parents[1]
ONNX_PATH = ROOT / "models" / "monkey_human.onnx"
META_PATH = ROOT / "models" / "monkey_human.meta.json"
METRICS_PATH = ROOT / "outputs" / "metrics.json"
TEST_DIR = ROOT / "data" / "split" / "test"
OPSET = 17


class ExportModel(torch.nn.Module):
    """Return the logit and the last conv-block activations (used for feature maps)."""

    def __init__(self, model):
        super().__init__()
        # Stop before the last MaxPool2d, so the feature maps keep the 12x12 shape.
        self.trunk = torch.nn.Sequential(*list(model.features.children())[:-1])
        self.final_pool = model.features[-1]
        self.pool = model.pool
        self.classifier = model.classifier

    def forward(self, image):
        activations = self.trunk(image)
        pooled = self.pool(self.final_pool(activations))
        return self.classifier(pooled), activations


def export():
    model, checkpoint, _ = load_model()
    image_size = int(checkpoint.get("image_size", IMAGE_SIZE))
    class_names = [str(name) for name in checkpoint.get("class_names", CLASS_NAMES)]

    wrapper = ExportModel(model).eval()
    dummy = torch.zeros(1, 3, image_size, image_size)
    torch.onnx.export(
        wrapper,
        dummy,
        str(ONNX_PATH),
        input_names=["input"],
        output_names=["logits", "acts"],
        opset_version=OPSET,
        do_constant_folding=True,
    )

    meta = {
        "format": 1,
        "class_names": class_names,
        "image_size": image_size,
        "normalize": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        "feature_maps": 8,
        "source": "models/monkey_human.pth",
        "opset": OPSET,
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {ONNX_PATH.name} ({ONNX_PATH.stat().st_size / 1024:.0f} KB) and metadata.")
    return model, image_size, class_names


def verify(model, image_size, class_names):
    """Check ONNX against PyTorch on the test split. Print the measured numbers."""
    from PIL import Image

    from backend.onnx_engine import load_onnx

    engine = load_onnx()
    transform = eval_transform(image_size)

    # Compare PyTorch and ONNX on one real image.
    sample = next(TEST_DIR.rglob("*.jpg"))
    with Image.open(sample) as raw_image:
        image = raw_image.convert("RGB")

        tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            torch_logits, torch_acts = ExportModel(model).eval()(tensor)
        onnx_logits, onnx_acts = engine.session.run(
            ["logits", "acts"], {"input": engine.preprocess(image).astype("float32")})
        logit_diff = abs(float(torch_logits.reshape(-1)[0]) - float(onnx_logits.reshape(-1)[0]))
        acts_diff = float(abs(torch_acts.numpy() - onnx_acts).max())
        print(f"PyTorch vs ONNX: logit difference {logit_diff:.7f}, activation difference {acts_diff:.7f}")

    correct = 0
    total = 0
    confusion = [[0, 0], [0, 0]]
    for index, name in enumerate(class_names):
        for path in sorted((TEST_DIR / name).glob("*")):
            with Image.open(path) as raw_image:
                result = engine.predict(raw_image.convert("RGB"))
            predicted = 1 if result["score"] >= 0.5 else 0
            total += 1
            correct += int(predicted == index)
            confusion[index][predicted] += 1

    accuracy = correct / total if total else 0.0
    print(f"ONNX test accuracy: {accuracy:.6f} ({correct}/{total})")
    print(f"ONNX confusion matrix: {confusion}")

    try:
        saved = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    if saved:
        saved_accuracy = float(saved.get("accuracy", -1))
        saved_confusion = saved.get("confusion_matrix")
        print(f"Saved metrics accuracy: {saved_accuracy:.6f}")
        if abs(saved_accuracy - accuracy) > 1e-6 or (saved_confusion and saved_confusion != confusion):
            raise SystemExit("ONNX results do not match outputs/metrics.json. Do not deploy this export.")


if __name__ == "__main__":
    exported_model, exported_size, exported_names = export()
    verify(exported_model, exported_size, exported_names)
