"""CNN model, shared image transforms and checkpoint loading.

The same transform and the same class order are used by training and by the web
server, so a prediction label always matches the label the model was trained on.
"""

from pathlib import Path

import torch
from torch import nn
from torchvision import transforms

IMAGE_SIZE = 96

# torchvision.datasets.ImageFolder sorts folder names alphabetically:
# "human" -> 0 and "monkey" -> 1. The model has one output, therefore the sigmoid
# output is the probability of index 1 (monkey) and 1 - output is human.
CLASS_NAMES = ["human", "monkey"]
CLASS_TO_IDX = {name: index for index, name in enumerate(CLASS_NAMES)}
POSITIVE_CLASS = CLASS_NAMES[1]

NORMALIZE_MEAN = (0.5, 0.5, 0.5)
NORMALIZE_STD = (0.5, 0.5, 0.5)

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "monkey_human.pth"


class ModelLoadError(RuntimeError):
    """The checkpoint is missing, unreadable or does not match this model."""


class MonkeyHumanCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(96, 64), nn.ReLU(inplace=True), nn.Dropout(0.4), nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def eval_transform(image_size=IMAGE_SIZE):
    """Transform used by validation, test and inference."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])


def train_transform(image_size=IMAGE_SIZE):
    """Transform used for the training split only."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=.15, contrast=.15, saturation=.12),
        transforms.ToTensor(),
        transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])


def last_conv_layer(model):
    """Return the last Conv2d layer, used as the Grad-CAM target."""
    layer = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            layer = module
    return layer


def load_model(path=None, device=None):
    """Load the checkpoint and return (model, checkpoint, device).

    Raises ModelLoadError with a short, user-safe message. The message never
    contains a local filesystem path, because it is shown in the API response.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(path) if path else MODEL_PATH

    if not checkpoint_path.is_file():
        raise ModelLoadError("Model checkpoint is missing. Run: python -m backend.train")

    try:
        # weights_only=True keeps checkpoint loading safe: only tensors and plain
        # Python values are allowed, never arbitrary pickled objects.
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception:
        raise ModelLoadError("Model checkpoint is unreadable. Retrain with: python -m backend.train")

    if not isinstance(checkpoint, dict) or "model_state" not in checkpoint:
        raise ModelLoadError("Model checkpoint format is not supported. Retrain the model.")

    class_map = checkpoint.get("class_to_idx")
    if class_map is not None and dict(class_map) != CLASS_TO_IDX:
        raise ModelLoadError("Model checkpoint class order does not match this app.")

    model = MonkeyHumanCNN()
    try:
        model.load_state_dict(checkpoint["model_state"])
    except Exception:
        raise ModelLoadError("Model checkpoint does not fit this model. Retrain the model.")

    model.eval()
    model.to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    checkpoint.setdefault("class_to_idx", dict(CLASS_TO_IDX))
    checkpoint.setdefault("class_names", list(CLASS_NAMES))
    checkpoint.setdefault("image_size", IMAGE_SIZE)
    return model, checkpoint, device
