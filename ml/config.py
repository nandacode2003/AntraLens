"""
ml/config.py
------------
Single source of truth for the training / evaluation pipeline.

Every value here is taken directly from the research notebook
(ml/notebooks/pepticulcer_btech.ipynb) and the thesis (Chapter 3, Tables 3.2-3.3),
so that the deployed system is the same model that is described in the report.
"""

from pathlib import Path
import os

# ── Paths ──────────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent

# Folder layout expected (same as the Colab notebook):
#   <DATASET_DIR>/train/{abnormal,normal}/*.jpg
#   <DATASET_DIR>/valid/{abnormal,normal}/*.jpg
#   <DATASET_DIR>/test/{abnormal,normal}/*.jpg
DATASET_DIR = Path(os.environ.get("PUD_DATASET_DIR", REPO_ROOT / "data" / "dataset peptic ulcer"))

ARTIFACTS_DIR = REPO_ROOT / "artifacts"          # everything the API needs at runtime
WORK_DIR      = REPO_ROOT / "ml" / "_work"       # feature caches, keras checkpoints (git-ignored)

SPLITS = ("train", "valid", "test")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# ── Data (thesis Table 3.2) ────────────────────────────────────────────────────
IMG_SIZE   = (260, 260)
BATCH_SIZE = 32
SEED       = 42

# image_dataset_from_directory sorts class folders alphabetically, so:
#   label 0 = "abnormal", label 1 = "normal"
# and the sigmoid output of every model is therefore P(normal).
# Throughout the system we report P(abnormal) = 1 - sigmoid, and treat
# "abnormal" (ulcer-bearing mucosa) as the POSITIVE class (thesis §3.9).
CLASS_NAMES = ["abnormal", "normal"]
POSITIVE_CLASS = "abnormal"

# Training-stream augmentation (notebook cell 9 / thesis Table 3.2)
AUGMENTATION = {
    "horizontal_flip": True,
    "rotation_factor": 0.05,
    "zoom_factor": 0.10,
    "contrast_factor": 0.10,
}

# ── Models (notebook cell 10 / thesis Table 3.3) ──────────────────────────────
EPOCHS = 5

BACKBONES = {
    # key               display name         learning rate  keras.applications ctor
    "resnet50":         {"display": "ResNet50",         "lr": 1e-3, "ctor": "ResNet50"},
    "densenet121":      {"display": "DenseNet121",      "lr": 5e-4, "ctor": "DenseNet121"},
    "vgg16":            {"display": "VGG16",            "lr": 1e-3, "ctor": "VGG16"},
    "efficientnetv2b2": {"display": "EfficientNetV2B2", "lr": 2e-4, "ctor": "EfficientNetV2B2"},
}

# Common classification head (thesis §3.5)
HEAD = {
    "dropout_1": 0.30,
    "dense_units": 256,
    "dropout_2": 0.25,
}

# Callbacks (notebook cell 10)
EARLY_STOPPING_PATIENCE = 5
REDUCE_LR = {"factor": 0.2, "patience": 3, "min_lr": 1e-7}

# ── Ensembles (notebook cells 15 & 17 / thesis §3.7) ──────────────────────────
# Weights are applied to model probabilities. Fusion is linear, so it does not
# matter whether P(normal) or P(abnormal) is fused.
ENSEMBLES = {
    "triple":   {"display": "Triple ensemble (ResNet50 + VGG16 + EfficientNetV2B2)",
                 "weights": {"resnet50": 1 / 3, "vgg16": 1 / 3, "efficientnetv2b2": 1 / 3}},
    "weighted": {"display": "Weighted ensemble (0.7 ResNet50 + 0.3 VGG16)",
                 "weights": {"resnet50": 0.7, "vgg16": 0.3}},
    "simple":   {"display": "Simple average (ResNet50 + VGG16)",
                 "weights": {"resnet50": 0.5, "vgg16": 0.5}},
}
DEFAULT_STRATEGY = "triple"
DECISION_THRESHOLD = 0.5      # thesis §3.8: fused P(abnormal) >= 0.5 -> abnormal

# ── Out-of-distribution gate (system extension, not in the thesis) ─────────────
# A Mahalanobis-distance detector on ResNet50 pooled features (Lee et al., 2018).
# Inputs that do not look like the endoscopic training distribution (a selfie,
# a food photo, a screenshot...) are rejected instead of being force-classified.
OOD_FEATURE_BACKBONE = "resnet50"
OOD_PCA_DIM = 128
OOD_PERCENTILE = 99.5          # threshold = this percentile of in-distribution validation distances
