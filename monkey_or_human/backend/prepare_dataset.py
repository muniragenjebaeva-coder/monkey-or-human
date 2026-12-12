from pathlib import Path
import random, shutil, csv
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLIT = ROOT / "data" / "split"
SEED = 42
random.seed(SEED)
for p in SPLIT.glob("*/*"):
    if p.is_file(): p.unlink()
for cls in ("monkey", "human"):
    files = []
    for p in (RAW / cls).iterdir():
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}: continue
        try:
            with Image.open(p) as im: im.verify()
            files.append(p)
        except Exception: print("Skipping invalid:", p.name)
    random.shuffle(files)
    n = len(files); n_train = int(n * .70); n_val = int(n * .15)
    groups = {"train": files[:n_train], "val": files[n_train:n_train+n_val], "test": files[n_train+n_val:]}
    for split, items in groups.items():
        dest = SPLIT / split / cls; dest.mkdir(parents=True, exist_ok=True)
        for i, src in enumerate(items, 1): shutil.copy2(src, dest / f"{cls}_{i:03d}{src.suffix.lower()}")
    print(f"{cls}: train={len(groups['train'])}, val={len(groups['val'])}, test={len(groups['test'])}")
print("Dataset split complete.")
