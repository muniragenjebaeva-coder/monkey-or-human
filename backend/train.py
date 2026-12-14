"""Train the CNN and write the checkpoint plus test metrics.

Run it separately from the web server:
    python -m backend.train
"""

import json
import random
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:  # works with "python -m backend.train" and "python backend/train.py"
    from backend.model import (CLASS_NAMES, CLASS_TO_IDX, IMAGE_SIZE, MonkeyHumanCNN,
                               eval_transform, train_transform)
except ImportError:  # pragma: no cover - direct script run
    from model import (CLASS_NAMES, CLASS_TO_IDX, IMAGE_SIZE, MonkeyHumanCNN,
                       eval_transform, train_transform)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "split"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
SEED = 42
EPOCHS = 15
BATCH_SIZE = 32
MODELS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_split(dataset, name):
    counts = {dataset.classes[index]: count for index, count in enumerate(
        np.bincount(dataset.targets, minlength=len(dataset.classes)).tolist())}
    empty = [label for label, count in counts.items() if count == 0]
    if empty:
        raise SystemExit(f"{name} split has no images for: {', '.join(empty)}")
    print(f"{name}: {counts}")
    return counts


def evaluate(loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, predictions, labels = 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images = images.to(device)
            targets = targets.float().to(device).view(-1, 1)
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(targets)
            predictions.extend((torch.sigmoid(logits).detach().cpu().numpy().ravel() >= .5).astype(int).tolist())
            labels.extend(targets.detach().cpu().numpy().ravel().astype(int).tolist())
    return total_loss / len(loader.dataset), accuracy_score(labels, predictions), labels, predictions


def plot_curves(history):
    for key, title, ylabel, filename in [
        ("accuracy", "Training and validation accuracy", "Accuracy", "accuracy.png"),
        ("loss", "Training and validation loss", "Loss", "loss.png"),
    ]:
        plt.figure(figsize=(7, 4))
        plt.plot(range(1, len(history["train_" + key]) + 1), history["train_" + key], label="Train")
        plt.plot(range(1, len(history["val_" + key]) + 1), history["val_" + key], label="Validation")
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.grid(alpha=.2)
        plt.tight_layout()
        plt.savefig(OUTPUTS / filename, dpi=140)
        plt.close()


def main():
    set_seed(SEED)
    for split in ("train", "val", "test"):
        if not (DATA / split).is_dir():
            raise SystemExit(f"Missing data/split/{split}. Run: python backend/prepare_dataset.py")

    train_ds = datasets.ImageFolder(DATA / "train", transform=train_transform(IMAGE_SIZE))
    val_ds = datasets.ImageFolder(DATA / "val", transform=eval_transform(IMAGE_SIZE))
    test_ds = datasets.ImageFolder(DATA / "test", transform=eval_transform(IMAGE_SIZE))

    # The class order must be identical to the order used by the web app.
    if list(train_ds.classes) != CLASS_NAMES:
        raise SystemExit(
            f"Dataset classes are {train_ds.classes}, expected {CLASS_NAMES}. "
            "Check data/split folder names.")
    for split_name, dataset in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
        check_split(dataset, split_name)

    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    global model, device
    model = MonkeyHumanCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0008, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=.5)

    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    best_val = float("inf")
    best_epoch = 0
    best_state = None
    started = time.time()

    for epoch in range(EPOCHS):
        train_loss, train_acc, _, _ = evaluate(train_loader, criterion, optimizer)
        val_loss, val_acc, _, _ = evaluate(val_loader, criterion)
        scheduler.step(val_loss)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(f"Epoch {epoch + 1:02d}/{EPOCHS} | train loss {train_loss:.4f} acc {train_acc:.3f} "
              f"| val loss {val_loss:.4f} acc {val_acc:.3f}", flush=True)

    # Test metrics come from the best validation checkpoint, not the last epoch.
    if best_state is None:
        raise SystemExit("Training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    test_loss, test_acc, y_true, y_pred = evaluate(test_loader, criterion)

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES)))).tolist()
    training_seconds = round(time.time() - started, 2)

    checkpoint = {
        "model_state": model.state_dict(),
        "class_to_idx": CLASS_TO_IDX,
        "class_names": list(CLASS_NAMES),
        "image_size": IMAGE_SIZE,
        "normalize_mean": [.5, .5, .5],
        "normalize_std": [.5, .5, .5],
        "epochs": EPOCHS,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "seed": SEED,
        "training_seconds": training_seconds,
        "history": history,
    }
    torch.save(checkpoint, MODELS / "monkey_human.pth")

    metrics = {
        "accuracy": test_acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "test_loss": test_loss,
        "confusion_matrix": matrix,
        "class_names": list(CLASS_NAMES),
        "image_size": IMAGE_SIZE,
        "train_images": len(train_ds),
        "validation_images": len(val_ds),
        "test_images": len(test_ds),
        "epochs": EPOCHS,
        "best_epoch": best_epoch,
        "seed": SEED,
        "training_seconds": training_seconds,
        "device": device,
        "classification_report": classification_report(
            y_true, y_pred, target_names=list(CLASS_NAMES), zero_division=0, output_dict=True),
    }
    (OUTPUTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_curves(history)

    summary = {key: metrics[key] for key in
               ("accuracy", "precision", "recall", "f1", "test_loss", "confusion_matrix",
                "best_epoch", "training_seconds", "device")}
    print("\nTEST METRICS:", json.dumps(summary, indent=2))


device = "cuda" if torch.cuda.is_available() else "cpu"
model = None

if __name__ == "__main__":
    main()
