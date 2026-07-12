"""
Flask dashboard for deepfake detection.

Browses a folder of videos, streams them inline, and runs the full inference
pipeline (frame sampling -> MTCNN face crop -> EfficientNet-B4) on demand.
The preprocessing and model mirror preprocess.py / train.py exactly.

Configuration (env vars): VIDEOS_DIR, MODEL_PATH, CSV_PATH, CLF_THRESHOLD.
"""

import os
import csv
import base64
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_file

import cv2
import numpy as np
import torch
import torch.nn as nn
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from mtcnn import MTCNN

app = Flask(__name__)

# ─── Config ──────────────────────────────────────────────────────────────────

VIDEOS_DIR = Path(os.environ.get("VIDEOS_DIR", "videos"))
MODEL_PATH = Path(os.environ.get("MODEL_PATH", "efficientnet_b4_deepfake_final.pth"))
CSV_PATH   = Path(os.environ.get("CSV_PATH",   "FF++_Metadata.csv"))

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
IMG_SIZE      = 224
FRAME_STEP    = 10
MAX_FRAMES    = 30
MIN_CONF      = 0.95
MIN_FACE_PX   = 60
MARGIN        = 0.20
REPORT_THRESHOLD = float(os.environ.get("CLF_THRESHOLD", "0.463"))

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Model (exact architecture from train.py) ─────────────────────────────────
class DeepfakeDetector(nn.Module):
    def __init__(self, dropout=0.5, pretrained=False):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b4", pretrained=pretrained,
            num_classes=0, global_pool="avg",
        )
        in_features = self.backbone.num_features  # 1792 for B4
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1),
        )

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(1)


def load_model():
    """
    Load a checkpoint robustly. Handles:
      best_model.pth / *_final.pth  -> {"state_dict": ..., "best_threshold": ...}
      raw state_dicts
    The CLF_THRESHOLD env var always overrides the stored threshold.
    """
    model = DeepfakeDetector(dropout=0.5, pretrained=False)
    best_threshold = REPORT_THRESHOLD

    if not MODEL_PATH.exists():
        print(f"[WARN] No checkpoint at {MODEL_PATH} - random weights (results meaningless)")
        return model.to(DEVICE).eval(), best_threshold

    try:
        ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    except Exception:
        print("[WARN] weights_only=True failed, retrying with weights_only=False")
        ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
        if "best_threshold" in ckpt:
            print(f"[Model] Checkpoint best_threshold = {float(ckpt['best_threshold']):.4f} "
                  f"(using report threshold {best_threshold:.4f})")
        else:
            print(f"[Model] No stored threshold; using report threshold = {best_threshold:.4f}")
        print(f"[Model] epoch={ckpt.get('epoch', '?')} phase={ckpt.get('phase', '?')} "
              f"val_auc={ckpt.get('val_auc', ckpt.get('best_val_auc', '?'))}")
    else:
        state_dict = ckpt
        print("[Model] Loaded raw state_dict")

    missing    = set(model.state_dict().keys()) - set(state_dict.keys())
    unexpected = set(state_dict.keys()) - set(model.state_dict().keys())
    if missing:
        print(f"[WARN] {len(missing)} missing keys: {list(missing)[:3]}")
    if unexpected:
        print(f"[WARN] {len(unexpected)} unexpected keys: {list(unexpected)[:3]}")

    model.load_state_dict(state_dict, strict=False)
    model.to(DEVICE).eval()

    with torch.no_grad():
        dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
        prob  = torch.sigmoid(model(dummy)).item()
    print(f"[Model] Loaded OK - dummy(zeros) prob = {prob:.4f}  device = {DEVICE}")
    return model, best_threshold


print("[Startup] Loading model...")
model, CLF_THRESHOLD = load_model()
print(f"[Startup] Threshold = {CLF_THRESHOLD:.4f}")

print("[Startup] Initialising MTCNN...")
detector = MTCNN()

# ─── Val transform — exact match to training ─────────────────────────────────
# Input MUST be an RGB uint8 HWC numpy array
val_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])

# ─── CSV metadata ─────────────────────────────────────────────────────────────
def load_csv_meta():
    meta = {}
    if not CSV_PATH.exists():
        return meta
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fp = row.get("File Path", "").strip()
            if fp:
                meta[Path(fp).name] = row
    return meta

csv_meta = load_csv_meta()

def find_meta(video_path: Path):
    return csv_meta.get(video_path.name, {})

# ─── MTCNN face crop (same parameters as preprocess.py) ──────────────────────
def crop_face_mtcnn(img_bgr):
    """
    Input:  BGR frame from cv2.VideoCapture
    Output: BGR face crop 224x224, or None if rejected
    """
    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)   # MTCNN expects RGB
    detections = detector.detect_faces(img_rgb)
    if not detections:
        return None
    best = max(detections, key=lambda d: d["confidence"])
    if best["confidence"] < MIN_CONF:
        return None
    x, y, bw, bh = best["box"]
    x, y = max(0, x), max(0, y)   # MTCNN can return negative coords
    if bw < MIN_FACE_PX or bh < MIN_FACE_PX:
        return None
    pad_x, pad_y = int(bw * MARGIN), int(bh * MARGIN)
    x1 = max(0, x - pad_x);      y1 = max(0, y - pad_y)
    x2 = min(w, x + bw + pad_x); y2 = min(h, y + bh + pad_y)
    face = img_bgr[y1:y2, x1:x2]
    if face.size == 0:
        return None
    return cv2.resize(face, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LANCZOS4)


@torch.no_grad()
def infer_face(face_bgr):
    """
    Mirrors the training eval pipeline exactly:
      BGR -> RGB -> val_transform -> model logits -> sigmoid
    """
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    tensor = val_transform(image=face_rgb)["image"]   # float32 CHW, ImageNet-normalised
    tensor = tensor.unsqueeze(0).to(DEVICE)           # (1, 3, 224, 224)
    logit  = model(tensor)
    return torch.sigmoid(logit).item()

# ─── API helpers ──────────────────────────────────────────────────────────────
def get_folders():
    if not VIDEOS_DIR.exists():
        return []
    folders = []
    for item in sorted(VIDEOS_DIR.iterdir()):
        if item.is_dir():
            vids = [v for v in item.iterdir() if v.suffix.lower() in VIDEO_EXTENSIONS]
            folders.append({"name": item.name, "count": len(vids)})
    return folders


def get_videos_in_folder(folder_name):
    folder = VIDEOS_DIR / folder_name
    if not folder.exists():
        return []
    videos = []
    for v in sorted(folder.iterdir()):
        if v.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        meta = find_meta(v)
        videos.append({
            "name":        v.name,
            "path":        str(v.relative_to(VIDEOS_DIR)),
            "label":       meta.get("Label", "unknown").lower(),
            "frame_count": meta.get("Frame Count", "—"),
            "width":       meta.get("Width", "—"),
            "height":      meta.get("Height", "—"),
            "codec":       meta.get("Codec", "—"),
            "size_mb":     meta.get("File Size(MB)", "—"),
        })
    return videos


def analyze_video(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"error": f"Cannot open video: {video_path.name}"}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Step 1 — frame extraction (every FRAME_STEP frames, max MAX_FRAMES)
    sampled_frames = []
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % FRAME_STEP == 0:
            sampled_frames.append(frame)
            if MAX_FRAMES and len(sampled_frames) >= MAX_FRAMES:
                break
        count += 1
    cap.release()

    n_extracted = len(sampled_frames)

    # Step 2 — MTCNN face detection & crop
    face_crops = []
    for frame in sampled_frames:
        crop = crop_face_mtcnn(frame)
        if crop is not None:
            face_crops.append(crop)

    n_faces    = len(face_crops)
    n_rejected = n_extracted - n_faces

    if n_faces == 0:
        return {
            "error": "No faces detected — video may have no clear frontal face, or confidence threshold is too high",
            "frames_extracted": n_extracted,
            "faces_detected":   0,
            "frames_rejected":  n_rejected,
            "video_info": {"fps": round(fps, 1), "width": width,
                           "height": height, "total_frames": total_frames},
        }

    # Step 3 — EfficientNet-B4 inference
    probs = [infer_face(face) for face in face_crops]

    avg_prob   = float(np.mean(probs))
    max_prob   = float(np.max(probs))
    std_prob   = float(np.std(probs))
    prediction = "FAKE" if avg_prob > CLF_THRESHOLD else "REAL"
    confidence = avg_prob if prediction == "FAKE" else (1.0 - avg_prob)

    # Step 4 — face thumbnails (up to 12 evenly spaced)
    frame_results = []
    indices = np.linspace(0, n_faces - 1, min(12, n_faces), dtype=int)
    for i in indices:
        p     = probs[i]
        label = "FAKE" if p > CLF_THRESHOLD else "REAL"
        _, buf = cv2.imencode(".jpg", face_crops[i], [cv2.IMWRITE_JPEG_QUALITY, 70])
        frame_results.append({
            "prob":  round(p, 4),
            "label": label,
            "thumb": base64.b64encode(buf).decode(),
        })

    # Probability distribution buckets [0-10%, ..., 90-100%]
    buckets = [0] * 10
    for p in probs:
        buckets[min(int(p * 10), 9)] += 1

    return {
        "prediction":       prediction,
        "confidence":       round(confidence * 100, 1),
        "threshold":        round(CLF_THRESHOLD, 4),
        "avg_prob":         round(avg_prob, 4),
        "max_prob":         round(max_prob, 4),
        "std_prob":         round(std_prob, 4),
        "frames_extracted": n_extracted,
        "faces_detected":   n_faces,
        "frames_rejected":  n_rejected,
        "all_probs":        [round(p, 4) for p in probs],
        "prob_buckets":     buckets,
        "frame_results":    frame_results,
        "video_info": {
            "fps":          round(fps, 1),
            "width":        width,
            "height":       height,
            "total_frames": total_frames,
            "duration_s":   round(total_frames / fps, 1) if fps > 0 else 0,
        },
    }

# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", folders=get_folders())

@app.route("/api/folders")
def api_folders():
    return jsonify(get_folders())

@app.route("/api/videos/<folder>")
def api_videos(folder):
    return jsonify(get_videos_in_folder(folder))

@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data       = request.json or {}
    rel_path   = data.get("path", "")
    video_path = VIDEOS_DIR / rel_path
    if not video_path.exists():
        return jsonify({"error": f"File not found: {rel_path}"}), 404
    return jsonify(analyze_video(video_path))

@app.route("/api/debug/model")
def api_debug_model():
    """Diagnostic — GET /api/debug/model to verify weights loaded correctly."""
    with torch.no_grad():
        z = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
        o = torch.ones(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
        prob_z = torch.sigmoid(model(z)).item()
        prob_o = torch.sigmoid(model(o)).item()
    return jsonify({
        "model_path":       str(MODEL_PATH),
        "model_exists":     MODEL_PATH.exists(),
        "device":           str(DEVICE),
        "threshold":        CLF_THRESHOLD,
        "n_params":         sum(p.numel() for p in model.parameters()),
        "prob_zeros_input": round(prob_z, 4),
        "prob_ones_input":  round(prob_o, 4),
        "tip": "If both probs are near 0.5, weights did not load. Check MODEL_PATH.",
    })

@app.route("/video/<path:rel_path>")
def serve_video(rel_path):
    p = VIDEOS_DIR / rel_path
    if not p.exists():
        return "Not found", 404
    return send_file(str(p), mimetype="video/mp4")


if __name__ == "__main__":
    print(f"[Config] VIDEOS_DIR = {VIDEOS_DIR}")
    print(f"[Config] MODEL_PATH = {MODEL_PATH}")
    print(f"[Config] CSV_PATH   = {CSV_PATH}")
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(debug=debug, host="127.0.0.1", port=5000)
