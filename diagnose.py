"""
diagnose.py — run this in the same folder as your model.pth
Usage: python diagnose.py --model path/to/model.pth [--video path/to/video.mp4]
It prints everything needed to debug the "always REAL" issue.
"""
import os
import sys, argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
IMG_SIZE = 224
DEVICE   = torch.device("cpu")  # CPU for diagnostics
REPORT_THRESHOLD = float(os.environ.get("CLF_THRESHOLD", "0.463"))

# ── 1. Inspect raw checkpoint ─────────────────────────────────────────────────
def inspect_checkpoint(path):
    print("\n" + "="*60)
    print("1. CHECKPOINT INSPECTION")
    print("="*60)
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"  ERROR loading: {e}")
        return None

    print(f"  Type: {type(ckpt)}")
    if isinstance(ckpt, dict):
        print(f"  Top-level keys: {list(ckpt.keys())}")
        for k, v in ckpt.items():
            if k == "state_dict":
                sd = v
                print(f"  state_dict: {len(sd)} keys")
                keys = list(sd.keys())
                print(f"    first 5 keys : {keys[:5]}")
                print(f"    last  5 keys : {keys[-5:]}")
                # Check head weights
                for hk in keys:
                    if "head" in hk or "classifier" in hk or "fc" in hk:
                        t = sd[hk]
                        print(f"    HEAD key '{hk}': shape={tuple(t.shape)} "
                              f"mean={t.float().mean().item():.4f} "
                              f"std={t.float().std().item():.4f}")
            elif k != "cfg":
                print(f"  {k}: {v}")
    elif hasattr(ckpt, "keys"):  # raw state_dict
        keys = list(ckpt.keys())
        print(f"  Raw state_dict: {len(keys)} keys")
        print(f"  first 5: {keys[:5]}")
        print(f"  last  5: {keys[-5:]}")
        return ckpt
    return ckpt


# ── 2. Build model and load weights ──────────────────────────────────────────
class DeepfakeDetector(nn.Module):
    def __init__(self, dropout=0.5):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b4", pretrained=False,
            num_classes=0, global_pool="avg")
        self.head = nn.Sequential(
            nn.Dropout(p=dropout), nn.Linear(self.backbone.num_features, 1))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(1)


def load_and_probe(path):
    print("\n" + "="*60)
    print("2. MODEL LOAD + WEIGHT PROBE")
    print("="*60)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    checkpoint_threshold = ckpt.get("best_threshold") if isinstance(ckpt, dict) else None
    threshold = REPORT_THRESHOLD
    if checkpoint_threshold is None:
        print("  best_threshold in checkpoint: <missing>")
    else:
        print(f"  best_threshold in checkpoint: {float(checkpoint_threshold)}")
    print(f"  threshold used for inference : {threshold}")

    model = DeepfakeDetector()
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"  Missing keys   ({len(missing)}): {missing[:5]}")
    print(f"  Unexpected keys({len(unexpected)}): {unexpected[:5]}")

    # Check head bias — this is the smoking gun for "always REAL"
    head_bias = None
    for name, p in model.named_parameters():
        if "head" in name and "bias" in name:
            head_bias = p.item()
            print(f"  Head bias: {head_bias:.4f} -> sigmoid = {torch.sigmoid(torch.tensor(head_bias)).item():.4f}")
        if "head" in name and "weight" in name:
            w = p.data
            print(f"  Head weight: shape={tuple(w.shape)} mean={w.mean().item():.4f} std={w.std().item():.4f}")

    model.eval()
    with torch.no_grad():
        # Probe with different constant inputs
        for val, name in [(0.0, "zeros"), (1.0, "ones"), (-1.0, "neg_ones")]:
            x = torch.full((1, 3, IMG_SIZE, IMG_SIZE), val)
            logit = model(x).item()
            prob  = torch.sigmoid(torch.tensor(logit)).item()
            print(f"  Input={name:8s} -> logit={logit:+.4f}  prob={prob:.4f}")

    return model, threshold


# ── 3. Test preprocessing pipeline ───────────────────────────────────────────
def test_preprocessing():
    print("\n" + "="*60)
    print("3. PREPROCESSING PIPELINE CHECK")
    print("="*60)
    # Simulate a frame: solid grey 1080p
    fake_frame_bgr = np.full((1080, 1920, 3), 128, dtype=np.uint8)

    # What val_transform sees — must be RGB uint8 HWC
    fake_rgb = cv2.cvtColor(fake_frame_bgr, cv2.COLOR_BGR2RGB)
    transform = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    tensor = transform(image=fake_rgb)["image"]
    print(f"  Transform output: shape={tuple(tensor.shape)} "
          f"dtype={tensor.dtype} "
          f"min={tensor.min().item():.4f} max={tensor.max().item():.4f}")
    # After ImageNet normalization, 128/255=0.502 → (0.502-0.485)/0.229 ≈ 0.074 for R channel
    expected_r = (128/255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    print(f"  Expected channel[0] value ~ {expected_r:.4f}, got {tensor[0].mean().item():.4f}")
    ok = abs(tensor[0].mean().item() - expected_r) < 0.01
    print(f"  Normalization: {'OK' if ok else 'WRONG'}")


# ── 4. End-to-end on a real video frame ──────────────────────────────────────
def test_video(video_path, model, threshold):
    print("\n" + "="*60)
    print("4. VIDEO INFERENCE TEST")
    print("="*60)
    try:
        from mtcnn import MTCNN
        detector = MTCNN()
        has_mtcnn = True
    except ImportError:
        has_mtcnn = False
        print("  MTCNN not available - skipping face detection, testing raw frames")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  Cannot open {video_path}")
        return

    transform = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])

    tested = 0
    model.eval()
    results = []
    with torch.no_grad():
        for frame_idx in range(0, 300, 10):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame_bgr = cap.read()
            if not ret:
                break

            if has_mtcnn:
                # Try face crop
                img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                dets = detector.detect_faces(img_rgb)
                if dets:
                    best = max(dets, key=lambda d: d["confidence"])
                    if best["confidence"] >= 0.95:
                        x, y, bw, bh = best["box"]
                        x, y = max(0, x), max(0, y)
                        h, w = frame_bgr.shape[:2]
                        px, py = int(bw * 0.2), int(bh * 0.2)
                        x1 = max(0, x-px); y1 = max(0, y-py)
                        x2 = min(w, x+bw+px); y2 = min(h, y+bh+py)
                        crop_bgr = frame_bgr[y1:y2, x1:x2]
                        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                    else:
                        crop_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                else:
                    crop_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            else:
                crop_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            tensor = transform(image=crop_rgb)["image"].unsqueeze(0)
            logit  = model(tensor).item()
            prob   = torch.sigmoid(torch.tensor(logit)).item()
            results.append(prob)
            print(f"  Frame {frame_idx:4d}: logit={logit:+.4f}  prob={prob:.4f}  "
                f"-> {'FAKE' if prob > threshold else 'REAL'}")
            tested += 1
            if tested >= 10:
                break
    cap.release()
    if results:
        print(f"\n  avg_prob = {np.mean(results):.4f}  max = {np.max(results):.4f}  min = {np.min(results):.4f}")
        print(f"  threshold = {threshold}")
        print(f"  Video verdict: {'FAKE' if np.mean(results) > threshold else 'REAL'}")

        # Check if logits are all near the same value (sign of bad weights)
        logits_range = np.max(results) - np.min(results)
        if logits_range < 0.05:
            print("\n  WARNING: All probs nearly identical - model may not have loaded correctly")
            print("    or the backbone is outputting near-constant features.")
        if np.max(results) < 0.1:
            print("\n  WARNING: All probs < 0.1 - head bias is strongly negative.")
            print("    Check that state_dict keys match the model architecture.")


# ── 5. Key name mapping check ─────────────────────────────────────────────────
def check_key_mapping(path):
    print("\n" + "="*60)
    print("5. STATE_DICT KEY MAPPING")
    print("="*60)
    ckpt  = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model = DeepfakeDetector()
    model_keys = set(model.state_dict().keys())
    ckpt_keys  = set(state.keys())
    matched    = model_keys & ckpt_keys
    missing    = model_keys - ckpt_keys
    unexpected = ckpt_keys - model_keys
    print(f"  Model keys   : {len(model_keys)}")
    print(f"  Ckpt keys    : {len(ckpt_keys)}")
    print(f"  Matched      : {len(matched)}  ({'perfect' if not missing and not unexpected else 'mismatch'})")
    if missing:
        print(f"  Missing  ({len(missing)}): {sorted(missing)[:10]}")
    if unexpected:
        print(f"  Unexpected ({len(unexpected)}): {sorted(unexpected)[:10]}")
    # Common fix: keys might be prefixed with "model." or "module."
    if unexpected:
        sample = next(iter(unexpected))
        if sample.startswith("model."):
            print("\n  FIX: keys are prefixed with 'model.' - strip it:")
            print("    state = {k.replace('model.','',1): v for k,v in state.items()}")
        elif sample.startswith("module."):
            print("\n  FIX: keys are prefixed with 'module.' (DataParallel) - strip it:")
            print("    state = {k.replace('module.','',1): v for k,v in state.items()}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to .pth file")
    parser.add_argument("--video", default=None, help="Path to a video file (optional)")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: model not found at {model_path}"); sys.exit(1)

    inspect_checkpoint(model_path)
    model, threshold = load_and_probe(model_path)
    test_preprocessing()
    check_key_mapping(model_path)

    if args.video:
        test_video(args.video, model, threshold)
    else:
        print("\n  (Pass --video path/to/video.mp4 for end-to-end frame test)")

    print("\n" + "="*60)
    print("DONE - paste the full output above to diagnose the issue")
    print("="*60)