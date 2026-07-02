"""
config.py
=========
Central configuration for the SL Currency Authenticity project.

EDIT THE PATHS BELOW to match your machine before running anything else.
"""

import os

# -----------------------------------------------------------------------
# 1. DATASET LOCATION
# -----------------------------------------------------------------------
# This is the folder that contains: test/ train/ valid/ dataset.yaml
# (from your screenshot). Use a raw string (r"...") on Windows so
# backslashes are not treated as escape characters.
DATASET_DIR = r"D:\New folder (39)\archive (1)\sl-currency-dataset-yolov"

# dataset.yaml lives directly inside DATASET_DIR
DATASET_YAML = os.path.join(DATASET_DIR, "dataset.yaml")

TRAIN_IMAGES = os.path.join(DATASET_DIR, "train", "images")
TRAIN_LABELS = os.path.join(DATASET_DIR, "train", "labels")
VALID_IMAGES = os.path.join(DATASET_DIR, "valid", "images")
VALID_LABELS = os.path.join(DATASET_DIR, "valid", "labels")
TEST_IMAGES  = os.path.join(DATASET_DIR, "test", "images")
TEST_LABELS  = os.path.join(DATASET_DIR, "test", "labels")

# -----------------------------------------------------------------------
# 2. PROJECT OUTPUT LOCATIONS  (created automatically, safe to leave as-is)
# -----------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")               # YOLO training runs
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")           # saved weights
CROPS_DIR = os.path.join(PROJECT_ROOT, "outputs", "crops")  # cropped note images
REPORTS_DIR = os.path.join(PROJECT_ROOT, "outputs", "reports")

for _d in (RUNS_DIR, MODELS_DIR, CROPS_DIR, REPORTS_DIR):
    os.makedirs(_d, exist_ok=True)

# Where the trained YOLO denomination-detector weights end up after training.
# train_yolo.py copies best.pt here automatically.
YOLO_WEIGHTS_PATH = os.path.join(MODELS_DIR, 'denomination_detector.pt')

# Where the trained anomaly autoencoder weights end up.
AUTOENCODER_WEIGHTS_PATH = os.path.join(MODELS_DIR, "authenticity_autoencoder.pt")

# -----------------------------------------------------------------------
# 3. CLASS NAMES  (must match dataset.yaml -- edit if yours differ)
# -----------------------------------------------------------------------
# These are typical Sri Lankan note denominations. Open your dataset.yaml
# and confirm the `names:` list matches this order -- if not, copy the
# exact list from dataset.yaml into CLASS_NAMES below.
#
# CONFIRMED from your actual dataset.yaml (10 classes -- Sri Lankan currency
# includes COINS (1, 2, 5, 10 rupees) as well as NOTES (20, 50, 100, 500,
# 1000, 5000)). Order matters -- this must match dataset.yaml's `names:` list
# exactly since YOLO class indices are positional.
CLASS_NAMES = [
    "1 ruppees", "10 ruppees", "100 ruppees", "1000 ruppees", "2 ruppees",
    "20 ruppees", "5 ruppees", "50 ruppees", "500 ruppees", "5000 ruppees",
]

# Denominations that are physical BANKNOTES (paper) -- these are the ones
# that actually have watermarks, security threads, micro-print, etc.
# The 1/2/5/10 rupee denominations are COINS in circulation -- Stage 2's
# note-specific security-feature checks (features/security_features.py)
# don't apply to them and are skipped for coin detections (see
# inference/pipeline.py::is_banknote()).
NOTE_DENOMINATIONS = {"20", "50", "100", "500", "1000", "5000"}
COIN_DENOMINATIONS = {"1", "2", "5", "10"}


def denomination_number(label: str) -> str:
    """Extracts the leading number from a class label like '1000 ruppees' -> '1000'."""
    return label.strip().split()[0] if label else ""


def is_banknote(label: str) -> bool:
    """
    True if the detected class is a paper note (vs a coin).
    Defaults to True (treat as note, run full analysis) for anything that
    isn't an explicitly recognized coin denomination -- e.g. 'unknown' or
    'no_note_detected' fallback labels should still get the full
    note-oriented pipeline rather than being silently skipped.
    """
    return denomination_number(label) not in COIN_DENOMINATIONS

# -----------------------------------------------------------------------
# 4. TRAINING HYPERPARAMETERS
# -----------------------------------------------------------------------
YOLO_MODEL_BASE = "yolov8n.pt"   # nano = fastest, good for a class project / CPU

# NOTE ON SPEED: at imgsz=640 on CPU, each epoch over ~7000 images takes
# roughly 70-90 minutes (observed). 60 epochs at that size would take DAYS.
# Your epoch-1 result already showed mAP50=0.81 -- this task (large,
# rectangular, visually distinct objects) converges fast, so you don't need
# anywhere near 60 epochs or full 640px on CPU. Recommended CPU settings:
#   YOLO_EPOCHS = 15        (patience=15 below will stop early if it plateaus)
#   YOLO_IMG_SIZE = 416     (~2-3x faster than 640, minimal accuracy loss for
#                            objects this large in frame)
# If you have access to a GPU (including free Google Colab), you can safely
# push YOLO_IMG_SIZE back to 640 and YOLO_EPOCHS to 60 -- a T4 GPU trains
# this in around 15-20 minutes total instead of days.
YOLO_EPOCHS = 15
YOLO_IMG_SIZE = 416
YOLO_BATCH = 16

AE_EPOCHS = 40
AE_BATCH = 16
AE_LR = 1e-3
AE_IMG_SIZE = 128   # security-feature crops are resized to this before the autoencoder

# -----------------------------------------------------------------------
# 5. AUTHENTICITY FUSION THRESHOLDS
# -----------------------------------------------------------------------
# These were updated from fusion/calibrate_thresholds.py run against the
# REAL trained autoencoder + feature extractor on the actual validation
# set (884 genuine images): feature_score p10=0.403, p50=0.620.
# ANOMALY_THRESHOLD_LOW/HIGH stay at reasonable likelihood-space defaults
# below (0-1 scale, after normalize_anomaly_error) -- re-run calibration
# again after any retraining to keep these current.
ANOMALY_THRESHOLD_LOW = 0.35   # below this reconstruction error -> looks genuine
ANOMALY_THRESHOLD_HIGH = 0.65  # above this -> looks suspicious
FEATURE_SCORE_LOW = 0.403
FEATURE_SCORE_HIGH = 0.620

def get_device():
    """Returns 'cuda' if a GPU is available and FORCE_CPU env var isn't set, else 'cpu'."""
    if os.environ.get("FORCE_CPU", "0") == "1":
        return "cpu"
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"

DEVICE = get_device()
