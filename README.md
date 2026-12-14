# ODAMMISAN YO MAYMUN?

A playful binary image-classification project for a Neural Networks / Image Recognition class. The app classifies an uploaded photo as **human** or **monkey** using a CNN built with PyTorch.

> Educational demo only. This is not a real identification system. The dataset is 200 images and the model is small, so results on new photos are not reliable.

## Features

- Upload an image or take a photo with the browser camera.
- Human / monkey probabilities and predicted class.
- Pixel Analysis: 32×32 grayscale pixel view.
- CNN feature-map previews.
- Grad-CAM heatmap to inspect image regions that influenced the prediction.
- Training and validation accuracy/loss charts.
- Test accuracy, precision, recall, F1 and confusion matrix.

## Stack

Python 3.11/3.12 · PyTorch + torchvision (CPU) · FastAPI + Uvicorn · HTML, CSS, vanilla JavaScript.

## Dataset

The supplied dataset is included in `data/raw/`:

- 100 human images
- 100 monkey images

`backend/prepare_dataset.py` uses seed 42 and creates a class-balanced 70/15/15 split: 140 train, 30 validation and 30 test images. It deletes the old split first, so it is safe to run again.

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python backend/prepare_dataset.py
python -m backend.train
uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

## Setup (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python backend/prepare_dataset.py
python -m backend.train
uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

Open http://127.0.0.1:8000

Smaller CPU-only install (about 200 MB instead of 2 GB, no CUDA packages):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-web.txt scikit-learn matplotlib
```

The repository already contains a trained checkpoint (`models/monkey_human.pth`), so you can skip training and only run the web server. Train again only when you change the dataset or the model.

Training runs for 15 epochs and saves the **best validation-loss** checkpoint to `models/monkey_human.pth`. Test metrics and charts are written to `outputs/`.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Deployment health check: `{"status":"ok","model_ready":true}` |
| GET | `/api/status` | Model state and test metrics |
| POST | `/api/predict` | Multipart image upload, returns prediction, probabilities, pixels, Grad-CAM |

Limits: JPG, PNG or WEBP, at most 8 MB, at most 6000 px per side, at most 16 megapixels. Errors return JSON with a `detail` message and a correct status code (400, 413, 429, 500, 503).

## Training run included in this archive

The included checkpoint was trained for 15 epochs on the fixed 30-image test split, on CPU:

- Accuracy: 0.933
- Precision: 0.882
- Recall: 1.000
- F1 score: 0.938
- Best epoch: 14 (chosen by validation loss)
- Confusion matrix: human 13/2, monkey 0/15

These values are re-checked against the included checkpoint and the current test split. They are the results of this run, not a guarantee of performance on new photos. The test set is small, so a few images can change the scores noticeably. Full values are in `outputs/metrics.json`.

## Publishing to GitHub

The project is in the `monkey-or-human` repository. To update it after a change:

```bash
git add .
git commit -m "Describe your change"
git push origin main
```

A public repository link shows the source code only. GitHub Pages cannot run this project, because the FastAPI server and PyTorch need a Python process. Other students cannot play the game from the repository link; they must download the code and run the setup commands on their own computer.

## Free hosting reality check

Measured on this project (CPU): the web server needs about 640 MiB of RAM with torchvision, and PyTorch alone needs about 531 MiB before the first prediction. The free web service on Render (verified 14 December 2026: 512 MB RAM, 0.1 CPU, 750 hours a month, no credit card, sleeps after 15 idle minutes) cannot hold that, so it will run out of memory. Hugging Face Spaces can no longer create free Docker or Gradio Spaces without PRO. A free virtual machine with more RAM normally needs a credit card.

So this project runs free on your own computer with the commands above. A public always-on free demo needs a host with at least 1 GB of RAM; if you need one, the smallest change is to export the checkpoint to ONNX and serve it with `onnxruntime` instead of PyTorch (about 150 MiB), but that is a new code path and is not included here.

## Notes

- The dataset is small (200 images), so test metrics can vary and should not be presented as evidence of real-world reliability.
- Only use images you have permission to use. Keep source and license information if required by the image provider.
- The camera works only on `https` or `localhost`, because browsers block camera access on plain `http` pages.
