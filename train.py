"""
=============================================================================
  Deepfake Detection — Training
  Architecture : EfficientNet-B4 (timm)  |  Dataset : FaceForensics++ (C23)
  Platform     : Kaggle (GPU T4 / P100) — also runs locally

  Input: one or more dataset roots produced by preprocess.py, each containing
    dataset_index.csv                        — frame_path,label,video_id[,split]
    preprocessed/<label>/<video_stem>/*.jpg  — 224x224 face crops
  (If dataset_index.csv is missing, records are recovered from
   preprocess_progress.json.)

  On Kaggle: upload each preprocess run's /kaggle/working output as a dataset,
  add them to this kernel, and list their roots in DATASET_ROOTS below.
  Stored frame paths (/kaggle/working/...) are remapped automatically.

  The merged data is deduplicated, balanced and split 80/10/10 at VIDEO level
  (frames of one video never cross splits), then EfficientNet-B4 is fine-tuned
  in two phases and evaluated at frame and video level.

  Outputs (under WORKING):
    checkpoints/best_model.pth                     — best val-AUC checkpoint
    checkpoints/efficientnet_b4_deepfake_final.pth — final export (used by app.py)
    checkpoints/metrics.json                       — test metrics + history
    figures/*.png                                  — curves, ROC, confusion matrix
=============================================================================
"""

import subprocess
import sys
from pathlib import Path

ON_KAGGLE = Path("/kaggle").exists()
if ON_KAGGLE:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet",
                           "timm", "albumentations", "opencv-python-headless",
                           "scikit-learn", "matplotlib", "seaborn", "tqdm"])

import inspect
import json
import random
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2

import matplotlib
matplotlib.use("Agg")          # headless — safe on Kaggle
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, roc_curve,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

def get_device():
    if not torch.cuda.is_available():
        return torch.device("cpu")
    major, _ = torch.cuda.get_device_capability(0)
    if major < 7:
        print(f"[WARN] GPU sm_{major}x not supported by PyTorch >= 2.0 -> CPU fallback")
        return torch.device("cpu")
    return torch.device("cuda")

DEVICE = get_device()
print(f"Device : {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU    : {torch.cuda.get_device_name(0)}")

# ▼▼▼ EDIT: roots of the preprocessed dataset(s) added to this kernel ▼▼▼
DATASET_ROOTS = [
    Path("/kaggle/input/preprocess-run-a"),
    Path("/kaggle/input/preprocess-run-b"),
] if ON_KAGGLE else [Path("output")]
# ▲▲▲ ─────────────────────────────────────────────────────────────────────────

WORKING        = Path("/kaggle/working") if ON_KAGGLE else Path("output")
CHECKPOINT_DIR = WORKING / "checkpoints"
FIGURES_DIR    = WORKING / "figures"
for d in [CHECKPOINT_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SPLIT_RATIOS = {"train": 0.80, "val": 0.10, "test": 0.10}

CFG = {
    "model_name"          : "efficientnet_b4",
    "img_size"            : 224,
    "batch_size"          : 64 if DEVICE.type == "cuda" else 16,
    # Phase 1 — backbone frozen, train head only
    "epochs_phase1"       : 10,
    "lr_phase1"           : 1e-4,
    # Phase 2 — unfreeze last 2 MBConv stages + head
    "epochs_phase2"       : 40,
    "lr_phase2"           : 1e-5,
    # Regularisation
    "weight_decay"        : 1e-2,
    "dropout"             : 0.5,
    "label_smoothing"     : 0.05,
    "grad_clip"           : 1.0,
    # AMP
    "use_amp"             : DEVICE.type == "cuda",
    # Early stopping
    "early_stop_patience" : 8,
    "clf_threshold"       : 0.5,
    # DataLoader
    "num_workers"         : 2,
}

print(json.dumps({k: str(v) for k, v in CFG.items()}, indent=2))

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 1 — LOAD & MERGE PREPROCESSED DATASETS
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  STEP 1 — LOADING PREPROCESSED DATASETS")
print("=" * 60)


def load_records(root: Path) -> pd.DataFrame:
    """
    Load the frame index from a preprocess.py output root.
    Prefers dataset_index.csv, falls back to preprocess_progress.json.
    """
    csv_candidates = sorted(root.rglob("dataset_index.csv"))
    if csv_candidates:
        df = pd.read_csv(csv_candidates[0])
        print(f"  Loaded {len(df):>6} frame records <- {csv_candidates[0]}")
        return df

    json_candidates = sorted(root.rglob("preprocess_progress.json"))
    if json_candidates:
        with open(json_candidates[0]) as f:
            data = json.load(f)
        df = pd.DataFrame(data.get("records", []))
        print(f"  Loaded {len(df):>6} frame records <- {json_candidates[0]} (checkpoint)")
        return df

    raise FileNotFoundError(
        f"Neither dataset_index.csv nor preprocess_progress.json found under {root}.\n"
        "Make sure the dataset is added to this kernel and DATASET_ROOTS is correct."
    )


def remap_frame_paths(df: pd.DataFrame, root: Path) -> pd.DataFrame:
    """
    frame_path values were written on the machine that ran preprocess.py
    (e.g. /kaggle/working/preprocessed/...). Re-anchor them at the
    'preprocessed' directory inside this dataset root.
    """
    def _remap(p: str) -> str:
        path = Path(p)
        if path.exists():
            return p
        try:
            idx = path.parts.index("preprocessed")
        except ValueError:
            return str(root / path.name)
        return str(root / Path(*path.parts[idx:]))

    df = df.copy()
    df["frame_path"] = df["frame_path"].apply(_remap)
    return df


def drop_missing_files(df: pd.DataFrame, name: str) -> pd.DataFrame:
    exists_mask = df["frame_path"].apply(lambda p: Path(p).exists())
    n_dropped = int((~exists_mask).sum())
    if n_dropped:
        print(f"  {name}: dropped {n_dropped} rows with missing files "
              f"(e.g. {df.loc[~exists_mask, 'frame_path'].iloc[0]})")
    return df[exists_mask].copy()


parts = []
for i, root in enumerate(DATASET_ROOTS):
    name = f"Dataset {chr(65 + i)}"
    print(f"\n{name}: {root}")
    df = load_records(root)
    df = remap_frame_paths(df, root)
    df = drop_missing_files(df, name)
    parts.append(df)

combined = pd.concat(parts, ignore_index=True)

for col in ["frame_path", "label", "video_id"]:
    if col not in combined.columns:
        raise ValueError(
            f"Expected column '{col}' in the frame index. "
            f"Found columns: {list(combined.columns)}"
        )

# Deduplicate on video_id + bare filename (guards against overlap between runs)
combined["_fname"] = combined["frame_path"].apply(lambda p: Path(p).name)
before = len(combined)
combined = combined.drop_duplicates(subset=["video_id", "_fname"]).drop(columns=["_fname"])
if before != len(combined):
    print(f"\n  Removed {before - len(combined)} duplicate frames (overlap between runs).")

if combined.empty:
    raise RuntimeError("No frame records found — check DATASET_ROOTS.")

print(f"\nCombined dataset : {len(combined)} frames, {combined['video_id'].nunique()} videos")
print("Label distribution:")
print(combined["label"].value_counts().to_string())

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 2 — BALANCE & SPLIT  (video-aware — no video leaks across splits)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  STEP 2 — BALANCE & SPLIT  (video-aware)")
print("=" * 60)

# The split is re-derived here (rather than reusing any stored 'split' column)
# so it stays consistent after merging several preprocess runs.
real_vids = sorted(combined.loc[combined["label"] == "real", "video_id"].unique())
fake_vids = sorted(combined.loc[combined["label"] == "fake", "video_id"].unique())
print(f"  Unique videos — real: {len(real_vids)}  fake: {len(fake_vids)}")

min_vids = min(len(real_vids), len(fake_vids))
random.Random(SEED).shuffle(real_vids)
random.Random(SEED).shuffle(fake_vids)
real_vids = real_vids[:min_vids]
fake_vids = fake_vids[:min_vids]
print(f"  After balance  — {min_vids} videos per class")


def split_video_ids(vids: list) -> dict:
    n       = len(vids)
    n_train = int(n * SPLIT_RATIOS["train"])
    n_val   = int(n * SPLIT_RATIOS["val"])
    return {
        "train": set(vids[:n_train]),
        "val"  : set(vids[n_train:n_train + n_val]),
        "test" : set(vids[n_train + n_val:]),
    }


split_of_video = {}
for vids in [real_vids, fake_vids]:
    for split_name, vid_set in split_video_ids(vids).items():
        for vid in vid_set:
            split_of_video[vid] = split_name

balanced = combined[combined["video_id"].isin(split_of_video)].copy()
balanced["split"] = balanced["video_id"].map(split_of_video)
balanced = balanced.sample(frac=1, random_state=SEED).reset_index(drop=True)

print("\nSplit statistics:")
for split in ["train", "val", "test"]:
    sub = balanced[balanced["split"] == split]
    print(f"  {split:5s} | {len(sub):>6} frames | "
          f"real={(sub.label == 'real').sum():>5}  "
          f"fake={(sub.label == 'fake').sum():>5}  "
          f"videos={sub.video_id.nunique()}")

merged_index = WORKING / "merged_dataset_index.csv"
balanced.to_csv(merged_index, index=False)
print(f"\nMerged index saved -> {merged_index}")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 3 — TRANSFORMS, DATASET & DATALOADERS
# ─────────────────────────────────────────────────────────────────────────────

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
IMG_SIZE      = CFG["img_size"]

# API compatibility shim for albumentations < 1.4 vs >= 1.4
_ic_params = inspect.signature(A.ImageCompression.__init__).parameters
_gn_params = inspect.signature(A.GaussNoise.__init__).parameters

ImageCompression = (
    A.ImageCompression(quality_range=(40, 95), p=0.4)
    if "quality_range" in _ic_params
    else A.ImageCompression(quality_lower=40, quality_upper=95, p=0.4)
)
GaussNoise = (
    A.GaussNoise(std_range=(0.04, 0.25), p=0.3)
    if "std_range" in _gn_params
    else A.GaussNoise(var_limit=(10.0, 80.0), p=0.3)
)

train_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    # Geometry
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=15, p=0.4),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=0, p=0.3),
    A.GridDistortion(num_steps=5, distort_limit=0.2, p=0.2),
    # Colour / texture
    A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1, p=0.5),
    A.RandomGamma(gamma_limit=(80, 120), p=0.3),
    A.CLAHE(clip_limit=4.0, p=0.2),
    A.Sharpen(alpha=(0.1, 0.4), lightness=(0.8, 1.2), p=0.2),
    # Compression / noise (simulates social-media recompression)
    ImageCompression,
    GaussNoise,
    A.GaussianBlur(blur_limit=(3, 5), p=0.2),
    # Partial occlusion
    A.CoarseDropout(max_holes=6, max_height=20, max_width=20,
                    min_holes=1, fill_value=0, p=0.2),
    # Normalisation
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])

val_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])


class DeepfakeFrameDataset(Dataset):
    """Frame-level dataset for deepfake detection."""

    LABEL_MAP = {"real": 0, "fake": 1}

    def __init__(self, df: pd.DataFrame, transform=None):
        self.df        = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        image = cv2.imread(row["frame_path"])
        if image is None:
            # Fallback: return zeros if file is missing (shouldn't happen)
            image = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            image = self.transform(image=image)["image"]

        label = torch.tensor(self.LABEL_MAP[row["label"]], dtype=torch.float32)
        return image, label, row["video_id"]


def make_loaders(balanced: pd.DataFrame):
    df_train = balanced[balanced["split"] == "train"]
    df_val   = balanced[balanced["split"] == "val"]
    df_test  = balanced[balanced["split"] == "test"]

    kw = dict(num_workers=CFG["num_workers"], pin_memory=(DEVICE.type == "cuda"))
    train_loader = DataLoader(
        DeepfakeFrameDataset(df_train, train_transform),
        batch_size=CFG["batch_size"], shuffle=True, **kw,
    )
    val_loader = DataLoader(
        DeepfakeFrameDataset(df_val, val_transform),
        batch_size=CFG["batch_size"], shuffle=False, **kw,
    )
    test_loader = DataLoader(
        DeepfakeFrameDataset(df_test, val_transform),
        batch_size=CFG["batch_size"], shuffle=False, **kw,
    )
    return train_loader, val_loader, test_loader


train_loader, val_loader, test_loader = make_loaders(balanced)
print(f"\nTrain batches : {len(train_loader)}")
print(f"Val   batches : {len(val_loader)}")
print(f"Test  batches : {len(test_loader)}")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 4 — MODEL : EfficientNet-B4 (two-phase fine-tuning)
# ─────────────────────────────────────────────────────────────────────────────

class DeepfakeDetector(nn.Module):
    """
    EfficientNet-B4 backbone (timm) + binary classification head.
    Head: GlobalAvgPool -> Dropout(0.5) -> Linear(1792 -> 1)
    Outputs logits; apply sigmoid for probabilities.
    """

    def __init__(self, dropout: float = 0.5, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b4",
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        in_features = self.backbone.num_features   # 1792 for B4
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1),
        )

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(1)

    def freeze_backbone(self):
        """Phase 1: freeze all backbone parameters."""
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_last_mbconv(self, n_blocks: int = 2):
        """Phase 2: unfreeze last n MBConv stages + final BN + conv_head."""
        for module in [self.backbone.bn2, self.backbone.conv_head]:
            for p in module.parameters():
                p.requires_grad = True
        for stage in list(self.backbone.blocks)[-n_blocks:]:
            for p in stage.parameters():
                p.requires_grad = True


model = DeepfakeDetector(dropout=CFG["dropout"]).to(DEVICE)
n_total     = sum(p.numel() for p in model.parameters())
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nTotal params     : {n_total:,}")
print(f"Trainable params : {n_trainable:,}")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 5 — LOSS, SCALER & TRAIN / EVAL FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

class BCEWithLabelSmoothing(nn.Module):
    """BCE loss with label smoothing to reduce over-confidence."""

    def __init__(self, smoothing: float = 0.05):
        super().__init__()
        self.smoothing = smoothing
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        targets_smooth = targets * (1 - self.smoothing) + 0.5 * self.smoothing
        return self.bce(logits, targets_smooth)


criterion = BCEWithLabelSmoothing(smoothing=CFG["label_smoothing"])
scaler    = torch.cuda.amp.GradScaler(enabled=CFG["use_amp"])


def train_one_epoch(model, loader, optimizer, scheduler=None):
    model.train()
    total_loss, all_labels, all_probs = 0.0, [], []

    for images, labels, _ in tqdm(loader, desc="  Train", leave=False):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=CFG["use_amp"]):
            logits = model(images)
            loss   = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            CFG["grad_clip"],
        )
        scaler.step(optimizer)
        scaler.update()

        if scheduler:
            scheduler.step()

        total_loss += loss.item() * len(images)
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(torch.sigmoid(logits).detach().cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    auc      = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
    return avg_loss, auc


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_loss, all_labels, all_probs, all_vids = 0.0, [], [], []

    for images, labels, vids in tqdm(loader, desc="  Eval ", leave=False):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=CFG["use_amp"]):
            logits = model(images)
            loss   = criterion(logits, labels)

        total_loss += loss.item() * len(images)
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(torch.sigmoid(logits).cpu().numpy())
        all_vids.extend(vids)

    avg_loss = total_loss / len(loader.dataset)
    auc      = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
    return avg_loss, auc, all_probs, all_labels, all_vids


def find_best_threshold(labels, probs):
    """Maximise F1 on the validation set."""
    best_t, best_f1 = 0.5, 0.0
    for t in np.linspace(0.1, 0.9, 81):
        preds = (np.array(probs) >= t).astype(int)
        f1    = f1_score(labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 6 — TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  STEP 3 — TRAINING")
print("=" * 60)

history        = defaultdict(list)
best_val_auc   = 0.0
best_threshold = CFG["clf_threshold"]
no_improve     = 0


def run_phase(phase: int, epochs: int, lr: float):
    global best_val_auc, best_threshold, no_improve

    print(f"\n-- Phase {phase} " + "-" * 45)

    if phase == 1:
        model.freeze_backbone()
        print("  Backbone frozen — training head only")
    else:
        model.unfreeze_last_mbconv(n_blocks=2)
        print("  Unfrozen last 2 MBConv stages + head")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params : {trainable:,}")

    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=CFG["weight_decay"],
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * len(train_loader),
    )

    for epoch in range(1, epochs + 1):
        train_loss, train_auc = train_one_epoch(model, train_loader, optimizer, scheduler)
        val_loss, val_auc, val_probs, val_labels, _ = evaluate(model, val_loader)
        epoch_threshold, epoch_f1 = find_best_threshold(val_labels, val_probs)

        history["phase"].append(phase)
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_auc"].append(train_auc)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)
        history["best_threshold"].append(epoch_threshold)

        print(f"  [P{phase}E{epoch:03d}] "
              f"train_loss={train_loss:.4f}  train_auc={train_auc:.4f}  "
              f"val_loss={val_loss:.4f}  val_auc={val_auc:.4f}  "
              f"threshold={epoch_threshold:.3f}  F1={epoch_f1:.4f}")

        if val_auc > best_val_auc:
            best_val_auc   = val_auc
            best_threshold = epoch_threshold
            no_improve     = 0
            torch.save({
                "state_dict"     : model.state_dict(),
                "cfg"            : CFG,
                "best_val_auc"   : float(best_val_auc),
                "best_threshold" : float(best_threshold),
                "epoch"          : int(epoch),
                "phase"          : int(phase),
            }, CHECKPOINT_DIR / "best_model.pth")
            print(f"  [OK] Checkpoint saved (val_auc={best_val_auc:.4f})")
        else:
            no_improve += 1
            if no_improve >= CFG["early_stop_patience"]:
                print(f"  Early stopping after {no_improve} epochs without improvement.")
                break


run_phase(phase=1, epochs=CFG["epochs_phase1"], lr=CFG["lr_phase1"])
no_improve = 0   # reset counter between phases
run_phase(phase=2, epochs=CFG["epochs_phase2"], lr=CFG["lr_phase2"])

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 7 — TEST EVALUATION (load best checkpoint)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  STEP 4 — TEST EVALUATION")
print("=" * 60)

ckpt = torch.load(CHECKPOINT_DIR / "best_model.pth", map_location=DEVICE)
model.load_state_dict(ckpt["state_dict"])
best_threshold = ckpt["best_threshold"]
print(f"Best checkpoint: phase={ckpt['phase']}  epoch={ckpt['epoch']}  "
      f"val_auc={ckpt['best_val_auc']:.4f}  threshold={best_threshold:.3f}")

test_loss, test_auc, test_probs, test_labels, test_vids = evaluate(model, test_loader)

# ── Frame-level metrics ───────────────────────────────────────────────────────
test_preds = (np.array(test_probs) >= best_threshold).astype(int)
metrics = {
    "frame_auc"      : float(test_auc),
    "frame_acc"      : float(accuracy_score(test_labels, test_preds)),
    "frame_precision": float(precision_score(test_labels, test_preds, zero_division=0)),
    "frame_recall"   : float(recall_score(test_labels, test_preds, zero_division=0)),
    "frame_f1"       : float(f1_score(test_labels, test_preds, zero_division=0)),
}

# ── Video-level aggregation (mean P(fake) per video) ─────────────────────────
vid_buckets = defaultdict(lambda: {"probs": [], "label": None})
for prob, label, vid in zip(test_probs, test_labels, test_vids):
    vid_buckets[vid]["probs"].append(prob)
    vid_buckets[vid]["label"] = int(label)

vid_scores = np.array([np.mean(v["probs"]) for v in vid_buckets.values()])
vid_labels = np.array([v["label"]          for v in vid_buckets.values()])
vid_preds  = (vid_scores >= best_threshold).astype(int)

metrics.update({
    "video_auc"      : float(roc_auc_score(vid_labels, vid_scores)) if len(set(vid_labels)) > 1 else 0.0,
    "video_acc"      : float(accuracy_score(vid_labels, vid_preds)),
    "video_precision": float(precision_score(vid_labels, vid_preds, zero_division=0)),
    "video_recall"   : float(recall_score(vid_labels, vid_preds, zero_division=0)),
    "video_f1"       : float(f1_score(vid_labels, vid_preds, zero_division=0)),
})

print("\n-- Test Metrics " + "-" * 44)
for k, v in metrics.items():
    print(f"  {k:<20} : {v:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 8 — FIGURES
# ─────────────────────────────────────────────────────────────────────────────

def save_fig(name: str):
    path = FIGURES_DIR / name
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> {path}")


# ── Training curves ───────────────────────────────────────────────────────────
hist_df = pd.DataFrame(history)

for phase in [1, 2]:
    ph = hist_df[hist_df["phase"] == phase]
    if ph.empty:
        continue
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(ph["epoch"], ph["train_loss"], label="Train Loss")
    axes[0].plot(ph["epoch"], ph["val_loss"],   label="Val Loss")
    axes[0].set_title(f"Phase {phase} — Loss"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot(ph["epoch"], ph["train_auc"], label="Train AUC")
    axes[1].plot(ph["epoch"], ph["val_auc"],   label="Val AUC")
    axes[1].set_title(f"Phase {phase} — AUC"); axes[1].legend(); axes[1].grid(alpha=.3)
    plt.suptitle(f"Training Curves — Phase {phase}", fontsize=12)
    plt.tight_layout()
    save_fig(f"training_curves_phase{phase}.png")

# ── Confusion matrix (video-level) ────────────────────────────────────────────
cm = confusion_matrix(vid_labels, vid_preds)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"], ax=ax)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title("Confusion Matrix — Video Level (TEST)")
plt.tight_layout()
save_fig("confusion_matrix.png")

# ── ROC curve (video-level) ───────────────────────────────────────────────────
if len(set(vid_labels)) > 1:
    fpr, tpr, _ = roc_curve(vid_labels, vid_scores)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {metrics['video_auc']:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Video Level (TEST)")
    ax.legend(); ax.grid(alpha=.3)
    plt.tight_layout()
    save_fig("roc_curve.png")

# ── Score distribution (video-level) ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(vid_scores[vid_labels == 0], bins=30, alpha=0.6, color="green", label="REAL")
ax.hist(vid_scores[vid_labels == 1], bins=30, alpha=0.6, color="red",   label="FAKE")
ax.axvline(best_threshold, color="black", ls="--", lw=1.5,
           label=f"Threshold={best_threshold:.3f}")
ax.set_xlabel("P(fake)"); ax.set_ylabel("Videos")
ax.set_title("Score Distribution — Video Level (TEST)")
ax.legend(); ax.grid(alpha=.3)
plt.tight_layout()
save_fig("score_distribution.png")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 9 — SAVE METRICS & EXPORT MODEL
# ─────────────────────────────────────────────────────────────────────────────

with open(CHECKPOINT_DIR / "metrics.json", "w") as f:
    json.dump({"metrics": metrics, "history": dict(history)}, f, indent=2)

final_path = CHECKPOINT_DIR / "efficientnet_b4_deepfake_final.pth"
torch.save({
    "state_dict"     : model.state_dict(),
    "cfg"            : CFG,
    "best_val_auc"   : float(best_val_auc),
    "best_threshold" : float(best_threshold),
    "metrics"        : metrics,
}, final_path)
print(f"\nModel exported  -> {final_path}")
print(f"Metrics JSON    -> {CHECKPOINT_DIR / 'metrics.json'}")

# Optional ONNX export
try:
    model.eval()
    dummy     = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
    onnx_path = CHECKPOINT_DIR / "efficientnet_b4_deepfake.onnx"
    torch.onnx.export(
        model, dummy, str(onnx_path),
        input_names=["image"], output_names=["logit"],
        dynamic_axes={"image": {0: "batch"}, "logit": {0: "batch"}},
        opset_version=17,
    )
    print(f"ONNX exported   -> {onnx_path}")
except Exception as e:
    print(f"ONNX export skipped: {e}")

print("\n[OK] Training pipeline complete.")
