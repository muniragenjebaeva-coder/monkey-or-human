# ODAMMISAN YO MAYMUN?

A playful binary image-classification project for a Neural Networks / Image Recognition class. The app classifies an uploaded photo as **human** or **monkey** using a CNN trained with PyTorch and served with ONNX Runtime.

> Educational demo only. This is not a real identification system. The dataset is 200 images and the model is small, so results on new photos are not reliable.

Live demo: add your Render URL here after the deploy steps below.

## Features

- Upload an image or take a photo with the browser camera.
- Human / monkey probabilities and predicted class.
- Pixel Analysis: 32×32 grayscale pixel view.
- CNN feature-map previews.
- Training and validation accuracy/loss charts.
- Test accuracy, precision, recall, F1 and confusion matrix.

## Stack

Python 3.11/3.12 · PyTorch + torchvision for training · ONNX Runtime for the web server · FastAPI + Uvicorn · HTML, CSS, vanilla JavaScript.

The web server never loads PyTorch. `models/monkey_human.onnx` (336 KB) holds the trained network, and the server runs it with ONNX Runtime and NumPy. This keeps the process small enough for a free host: measured peak memory is about 157 MiB with 512 MB available.

## Dataset

The supplied dataset is included in `data/raw/`:

- 100 human images
- 100 monkey images

`backend/prepare_dataset.py` uses seed 42 and creates a class-balanced 70/15/15 split: 140 train, 30 validation and 30 test images. It deletes the old split first, so it is safe to run again.

## Run the web app (no training needed)

The trained model is in the repository, so you only need the small runtime:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-web.txt
uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

Open http://127.0.0.1:8000

## Train again (optional)

```bash
pip install -r requirements.txt
python backend/prepare_dataset.py
python -m backend.train
python -m backend.export_onnx
```

Training runs for 15 epochs and saves the best validation-loss checkpoint to `models/monkey_human.pth`. `backend/export_onnx.py` converts that checkpoint to `models/monkey_human.onnx` and `models/monkey_human.meta.json`, then checks the ONNX predictions against PyTorch and `outputs/metrics.json`. Run it again after every new training run.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Deployment health check: `{"status":"ok","model_ready":true}` |
| GET | `/api/status` | Model state and test metrics |
| POST | `/api/predict` | Multipart image upload, returns prediction, probabilities, pixels, feature maps |

Limits: JPG, PNG or WEBP, at most 8 MB, at most 6000 px per side, at most 16 megapixels. Errors return JSON with a `detail` message and a correct status code (400, 413, 429, 500, 503).

## Training run included in this repository

The included model was trained for 15 epochs on the fixed 30-image test split, on CPU:

- Accuracy: 0.933
- Precision: 0.882
- Recall: 1.000
- F1 score: 0.938
- Best epoch: 14 (chosen by validation loss)
- Confusion matrix: human 13/2, monkey 0/15

The ONNX model gives the same predictions as the checkpoint: the largest logit difference is 0.0000002, and the ONNX test accuracy is also 28/30 with the same confusion matrix. These are the results of this run, not a guarantee of performance on new photos. The test set is small, so a few images can change the scores noticeably. Full values are in `outputs/metrics.json`.

## Deploy to Render (free, 512 MB RAM)

Render's free plan gives 512 MB RAM, 0.1 CPU, 750 hours a month and no credit card. The measured peak memory of this app is about 157 MiB, so it fits.

Files in this repository already contain the needed settings, so do this:

1. Push the repository to GitHub.
2. Go to https://dashboard.render.com/register and sign up with your GitHub account (no card).
3. In the dashboard, click **New** and then **Web Service**.
4. Connect GitHub if Render asks, then select the `monkey-or-human` repository and click **Connect**.
5. Set these fields:
   - **Name**: `monkey-or-human` (this becomes part of your public link).
   - **Language**: `Python 3`.
   - **Branch**: `main`.
   - **Build Command**: `pip install -r requirements-web.txt`
   - **Start Command**: `uvicorn backend.app:app --host 0.0.0.0 --port $PORT`
   - **Instance Type**: `Free`.
6. Open **Advanced**, click **Add Environment Variable**, and set `PYTHON_VERSION` to `3.12.3`. Render's default Python 3.14 has no ONNX Runtime wheel yet, so the build fails without this.
7. Click **Create Web Service**. The first build takes about 3 minutes.
8. When the status shows **Live**, open the link Render shows, for example `https://monkey-or-human.onrender.com`. That link is for other students: upload an image and the game works in the browser.

If you prefer a one-click setup, Render reads `render.yaml` instead: click **New**, then **Blueprint**, choose the repository, and click **Apply**.

Good to know about the free plan:

- The service sleeps after 15 minutes without visitors. The next visitor waits about one minute while it wakes.
- 750 free hours a month are enough for one service that runs all month.
- The camera needs HTTPS. The Render link uses HTTPS, so the camera button works there.

## Publishing to GitHub

```bash
git add .
git commit -m "Describe your change"
git push origin main
```

Render redeploys automatically after each push to `main`.

A public repository link shows the source code only. GitHub Pages cannot run this project, because the FastAPI server needs a Python process.

## Notes

- The dataset is small (200 images), so test metrics can vary and should not be presented as evidence of real-world reliability.
- Only use images you have permission to use. Keep source and license information if required by the image provider.
- The camera works only on `https` or `localhost`, because browsers block camera access on plain `http` pages.
