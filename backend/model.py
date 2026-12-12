from pathlib import Path
import torch
from torch import nn

IMAGE_SIZE = 96
CLASS_NAMES = ["monkey", "human"]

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
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(96, 64), nn.ReLU(inplace=True), nn.Dropout(0.4), nn.Linear(64, 1))
    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))

def load_model(path=None, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    path = Path(path or Path(__file__).resolve().parents[1] / "models" / "monkey_human.pth")
    model = MonkeyHumanCNN().to(device)
    if path.exists():
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        return model, checkpoint, device
    return None, None, device
