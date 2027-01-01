"""Project-wide paths and experiment constants (fundus identity authentication)."""

from __future__ import annotations

import os
from pathlib import Path

# Repository root = .../computer-vision ; workspace root = its parent.
REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent

# Dataset root (FIRE + Vistel). Override with the FUNDUS_DATA_ROOT env variable.
DATA_ROOT = Path(os.environ.get("FUNDUS_DATA_ROOT", r"F:/计算机视觉实验作业/dataset"))

# All generated artefacts live under outputs/ next to the code.
OUTPUT_DIR = Path(os.environ.get("FUNDUS_OUTPUT_DIR", REPO_ROOT / "outputs"))
INDEX_DIR = OUTPUT_DIR / "index"
FEATURE_DIR = OUTPUT_DIR / "features"
CACHE_DIR = OUTPUT_DIR / "cache"
SCORE_DIR = OUTPUT_DIR / "scores"
RESULT_DIR = OUTPUT_DIR / "results"
FIGURE_DIR = OUTPUT_DIR / "figures"
ERROR_DIR = OUTPUT_DIR / "error_cases"
LOG_DIR = OUTPUT_DIR / "logs"

# Preprocessing / working resolution. 768x768 is also the contract expected by
# the team's augment.py (AUGMENTATION_PLAN operates on 768x768 records).
WORK_SIZE = 768
GLOBAL_SIZE = 512
GLOBAL_HOG_SIZE = 256

# Frozen split / random seed.
SPLIT_SEED = 2026

# Keypoint matching.
SIFT_NFEATURES = 3000
SIFT_CONTRAST = 0.02
SIFT_EDGE = 10.0
RATIO_TEST = 0.75
RANSAC_REPROJ = 4.0
RANSAC_MAX_ITERS = 2000
RANSAC_CONFIDENCE = 0.995

# Deep keypoint slot (XFeat, CVPR 2024; ONNX weights shipped in models/).
DEEP_MODEL_DIR = REPO_ROOT / "models"
XFEAT_MODEL = DEEP_MODEL_DIR / "xfeat.onnx"
XFEAT_INPUT_SIZE = 640          # native network input (80x80 descriptor grid)
XFEAT_MAX_KEYPOINTS = 3000      # same budget as SIFT nfeatures
XFEAT_SCORE_THRESHOLD = 0.0     # default 0.5 keeps only ~7 keypoints on fundus

# Threshold tuning objective.
THRESHOLD_OBJECTIVE = "youden_j"  # maximise TPR - FPR on the validation split


def ensure_output_dirs() -> None:
    for path in (
        OUTPUT_DIR,
        INDEX_DIR,
        FEATURE_DIR,
        FEATURE_DIR / "global",
        FEATURE_DIR / "keypoint",
        CACHE_DIR,
        SCORE_DIR,
        RESULT_DIR,
        FIGURE_DIR,
        ERROR_DIR,
        LOG_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
