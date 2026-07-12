<div align="center">

# Deepfake Detection

**EfficientNet-B4 · FaceForensics++ · MTCNN face extraction · Flask web UI**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-2.3+-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![timm](https://img.shields.io/badge/timm-EfficientNet--B4-orange)](https://github.com/huggingface/pytorch-image-models)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#license)

Detection of AI-manipulated faces in video: frame extraction, face cropping,
classification, and a web dashboard for inspection.

</div>

---

## Contents

| Component | File | Description |
|---|---|---|
| Preprocessing | `preprocess.py` | Frame sampling + MTCNN face cropping of FaceForensics++ videos; writes `preprocessed/` crops and a `dataset_index.csv` frame index |
| Training | `train.py` | Merges one or more preprocessing outputs, balances and splits at video level, fine-tunes EfficientNet-B4 in two phases, evaluates and exports |
| Web app | `app.py` | Flask dashboard: browse videos, stream them inline, run the detector, inspect per-frame scores |
| Diagnostics | `diagnose.py` | Inspects a checkpoint and traces a prediction end-to-end (debugs the "always REAL" problem) |
| Notebooks | `notebooks/` | Kaggle versions of the two pipeline stages (`preprocess.ipynb`, `train.ipynb`) |
| Templates | `templates/` | UI for the Flask app |

---

## How it works

```
video.mp4 -> frame sampling -> MTCNN face detection -> crop + margin
          (every 10th frame)   (conf >= 0.95, >= 60px)    (20%)
                                                            |
                                                            v
   FAKE / REAL <- threshold <- mean score <- EfficientNet-B4
                                        (224x224, ImageNet norm)
```

1. **Sampling** — up to 30 frames per video, one every 10 frames.
2. **Face extraction** — MTCNN keeps confident (>= 0.95), large-enough (>= 60 px) faces and adds a 20% margin around each crop.
3. **Classification** — each face is resized to 224x224, normalized with ImageNet statistics, and scored by an EfficientNet-B4 backbone with a dropout + linear head (sigmoid output).
4. **Verdict** — per-frame probabilities are averaged; the video is flagged **FAKE** when the mean score crosses the calibrated threshold (default `0.463`, tunable via `CLF_THRESHOLD`).

### Model architecture

```python
backbone = timm.create_model("efficientnet_b4", num_classes=0, global_pool="avg")  # 1792-d features
head     = nn.Sequential(nn.Dropout(0.5), nn.Linear(1792, 1))                      # + sigmoid
```

Trained on **FaceForensics++ (C23)** face crops on Kaggle (T4/P100), with
albumentations augmentation, class balancing, and a video-aware 80/10/10
train/val/test split (frames of one video never cross splits). Metrics
tracked: ROC-AUC, accuracy, precision, recall, F1, confusion matrix — at
frame and video level.

---

## Training pipeline (Kaggle)

The two stages share one data contract: `preprocess.py` writes
`dataset_index.csv` with columns `frame_path,label,video_id,split` plus the
`preprocessed/<label>/<video_stem>/frame_XXXXX.jpg` crops, and `train.py`
consumes exactly that (it also accepts the `preprocess_progress.json`
checkpoint of an interrupted run).

1. **Preprocess** — run `preprocess.py` (or `notebooks/preprocess.ipynb`) on a
   kernel with the FaceForensics++ C23 dataset attached. To parallelize over
   several sessions, give each one a CSV slice via `ROW_OFFSET` / `ROW_LIMIT`.
   The script checkpoints every 10 videos and resumes automatically.
2. **Publish** — save each session's `/kaggle/working` output as a Kaggle
   dataset.
3. **Train** — add those dataset(s) to a GPU kernel, list them in
   `DATASET_ROOTS` at the top of `train.py` (or `notebooks/train.ipynb`), and
   run. Stored frame paths are remapped automatically; overlapping frames
   between sessions are deduplicated.

Both scripts also run locally: without a `/kaggle` directory they read from
`data/` and write to `output/`.

---

## Web app quick start

```bash
# 1. Clone
git clone https://github.com/KhUssef/deepfake-detection.git
cd deepfake-detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Point the app at your data & weights
#    (PowerShell: use  $env:VIDEOS_DIR = "..."  syntax)
export VIDEOS_DIR="path/to/FaceForensics++_C23"
export MODEL_PATH="efficientnet_b4_deepfake_final.pth"
export CSV_PATH="path/to/FF++_Metadata.csv"

# 4. Launch
python app.py
# -> open http://localhost:5000
```

> **Note:** The trained weights (`efficientnet_b4_deepfake_final.pth`, ~70 MB)
> are not committed to the repo. Train your own with `train.py`, or drop an
> existing checkpoint next to `app.py`.

### Configuration

| Env var | Default | Purpose |
|---|---|---|
| `VIDEOS_DIR` | `videos` | Root folder of videos (one sub-folder per group) |
| `MODEL_PATH` | `efficientnet_b4_deepfake_final.pth` | Trained checkpoint |
| `CSV_PATH` | `FF++_Metadata.csv` | Ground-truth metadata CSV (optional) |
| `CLF_THRESHOLD` | `0.463` | FAKE/REAL decision threshold |
| `FLASK_DEBUG` | `0` | Set to `1` to enable Flask debug mode |

---

## Web dashboard features

- Paginated video grid with folder sidebar, search and label filters
- Inline player with byte-range streaming
- Frame-by-frame score timeline and score distribution histogram
- Face thumbnail gallery with per-frame probabilities
- Run-info panel: device, backend, MTCNN status, processing time

---

## Troubleshooting

Model predicting **REAL** for everything? Run the diagnostic tool:

```bash
python diagnose.py --model efficientnet_b4_deepfake_final.pth --video sample.mp4
```

It inspects the raw checkpoint (keys, head shape, weight stats), rebuilds the
architecture, and traces a prediction end-to-end so you can see exactly where
things diverge.

---

## Project layout

```
deepfake-detection/
├── preprocess.py           # Stage 1: frame extraction + MTCNN face crops
├── train.py                # Stage 2: EfficientNet-B4 two-phase fine-tuning
├── app.py                  # Flask web app (inference + dashboard)
├── diagnose.py             # Checkpoint / prediction debugger
├── notebooks/
│   ├── preprocess.ipynb    # Kaggle version of preprocess.py
│   └── train.ipynb         # Kaggle version of the training stage
├── templates/              # Jinja2 templates
├── requirements.txt
└── README.md
```

---

## Context

Final project for an Image Processing (*traitement d'image*) course:
classical video/frame handling (OpenCV), face detection (MTCNN), and
deep-learning classification (PyTorch + timm).

## License

Released under the MIT License. FaceForensics++ data is subject to its
[own terms of use](https://github.com/ondyari/FaceForensics).
