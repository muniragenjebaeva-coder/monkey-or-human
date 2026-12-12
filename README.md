# ODAMMISAN YO MAYMUN?

A playful binary image-classification project for a Neural Networks / Image Recognition class. The app classifies an uploaded photo as **human** or **monkey** using a CNN built with PyTorch.

## Features

- Upload an image or take a photo with the browser camera.
- Human / monkey probabilities and predicted class.
- Pixel Analysis: 32×32 grayscale pixel view.
- CNN feature-map previews.
- Grad-CAM heatmap to inspect image regions that influenced the prediction.
- Training and validation accuracy/loss charts.
- Test accuracy, precision, recall, F1 and confusion matrix.

## Dataset

The supplied dataset is included in `data/raw/`:

- 100 human images
- 100 monkey images

The split script uses a fixed random seed and creates a stratified-by-class 70/15/15 split: 140 train, 30 validation and 30 test images total.

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python backend/prepare_dataset.py
python backend/train.py
uvicorn backend.app:app --reload
```

Open http://127.0.0.1:8000

## Setup (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python backend/prepare_dataset.py
python backend/train.py
uvicorn backend.app:app --reload
```

Training runs for 15 epochs and saves the best validation-loss checkpoint to `models/monkey_human.pth`. Metrics and charts are saved in `outputs/`.

## GitHub

Create a new GitHub repository, then from this folder run:

```bash
git init
git add .
git commit -m "Build monkey or human CNN classifier"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

## Notes

- The dataset is small (200 images), so test metrics can vary and should not be presented as evidence of real-world reliability.
- Only use images you have permission to use. Keep source and license information if required by the image provider.
- The app rejects images larger than 8 MB and accepts JPG, PNG and WEBP.

## Training run included in this archive

The included checkpoint was trained for all 15 epochs. On this fixed 30-image test split, the run recorded:

- Accuracy: 0.900
- Precision: 0.875
- Recall: 0.933
- F1 score: 0.903

These are the results from this run, not a guarantee of performance on new photos. The test set is small, so a few images can change the scores noticeably. Full values and the confusion matrix are in `outputs/metrics.json`.
