"""Split data/raw into train/val/test folders.

The split is repeatable: the old split folder is deleted first, so running this
script twice never leaves stale or duplicated images.
"""

import random
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLIT = ROOT / "data" / "split"
SEED = 42
CLASSES = ("human", "monkey")
TRAIN_RATIO, VAL_RATIO = 0.70, 0.15
MIN_SIDE = 32


def valid_images(class_dir):
    files = []
    for path in sorted(class_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
                image.convert("RGB")
        except Exception:
            print("Skipping invalid image:", path.name)
            continue
        if min(width, height) < MIN_SIDE:
            print("Skipping small image:", path.name)
            continue
        files.append(path)
    return files


def main():
    random.seed(SEED)
    if not RAW.is_dir():
        raise SystemExit(f"Raw dataset folder is missing: {RAW}")
    for name in CLASSES:
        if not (RAW / name).is_dir():
            raise SystemExit(f"Raw dataset folder is missing: data/raw/{name}")

    # Start from a clean split so repeated runs are identical.
    shutil.rmtree(SPLIT, ignore_errors=True)

    totals = {"train": 0, "val": 0, "test": 0}
    for name in CLASSES:
        files = valid_images(RAW / name)
        if len(files) < 10:
            raise SystemExit(f"Not enough valid images in data/raw/{name} (found {len(files)}).")
        random.shuffle(files)
        count = len(files)
        n_train = int(count * TRAIN_RATIO)
        n_val = int(count * VAL_RATIO)
        groups = {
            "train": files[:n_train],
            "val": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:],
        }
        for split, items in groups.items():
            destination = SPLIT / split / name
            destination.mkdir(parents=True, exist_ok=True)
            for index, source in enumerate(items, start=1):
                shutil.copy2(source, destination / f"{name}_{index:03d}{source.suffix.lower()}")
            totals[split] += len(items)
        print(f"{name}: train={len(groups['train'])}, val={len(groups['val'])}, test={len(groups['test'])}")

    print(f"Dataset split complete: train={totals['train']}, val={totals['val']}, test={totals['test']}.")


if __name__ == "__main__":
    main()
