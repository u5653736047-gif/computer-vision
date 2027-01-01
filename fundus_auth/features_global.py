"""Global image feature slot: classical global descriptors.

Four complementary global descriptors are implemented and compared:

* ``hog``   - spatial Histogram of Oriented Gradients on the CLAHE green
              channel (captures global vessel layout and orientation).
* ``color`` - HSV colour histogram (Hellinger-normalised), global appearance
              / pigmentation / illumination signature.
* ``lbp``   - uniform Local Binary Patterns on a 6x6 spatial grid (retinal
              texture, rotation-robust local micro-structure).
* ``gabor`` - Gabor filter-bank energy on a 4x4 grid (multi-scale texture).

All descriptors are compared with cosine similarity; no geometric
normalisation is applied in the main variant (this is intentional: the report
quantifies how much the lack of registration hurts on FIRE vs. Vistel).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import FEATURE_DIR, GLOBAL_SIZE, WORK_SIZE, ensure_output_dirs
from .preprocess import prepare_global_inputs, preprocess_record

GLOBAL_CACHE = FEATURE_DIR / "global"
DESCRIPTORS = ("hog", "color", "lbp", "gabor")


# ---------------------------------------------------------------------------
# Descriptor implementations
# ---------------------------------------------------------------------------


def hog_descriptor(image_u8: np.ndarray, size: int = 256, cell: int = 32, nbins: int = 9) -> np.ndarray:
    """Dense HOG: 32x32 cells, 2x2-cell blocks with stride 1, L2-Hys."""
    x = cv2.resize(image_u8, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx * gx + gy * gy)
    angle = (np.arctan2(gy, gx) % np.pi) * 180.0 / np.pi
    bins = np.minimum((angle / (180.0 / nbins)).astype(np.int32), nbins - 1)
    n_cells = size // cell
    hist = np.zeros((n_cells, n_cells, nbins), np.float32)
    for by in range(n_cells):
        for bx in range(n_cells):
            cell_bins = bins[by * cell : (by + 1) * cell, bx * cell : (bx + 1) * cell].ravel()
            cell_mag = magnitude[by * cell : (by + 1) * cell, bx * cell : (bx + 1) * cell].ravel()
            hist[by, bx] = np.bincount(cell_bins, weights=cell_mag, minlength=nbins)
    blocks = []
    for by in range(n_cells - 1):
        for bx in range(n_cells - 1):
            block = hist[by : by + 2, bx : bx + 2].ravel()
            block = block / (np.sqrt((block**2).sum()) + 1e-6)
            block = np.minimum(block, 0.2)
            block = block / (np.sqrt((block**2).sum()) + 1e-6)
            blocks.append(block)
    vector = np.concatenate(blocks).astype(np.float32)
    return vector / (np.linalg.norm(vector) + 1e-6)


def color_descriptor(bgr: np.ndarray, fov_mask: np.ndarray, bins: int = 32) -> np.ndarray:
    """HSV colour histogram (32 bins x 3 channels), square-root (Hellinger) form."""
    image = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    mask = (cv2.resize(fov_mask, (256, 256), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    parts = []
    for channel, upper in ((0, 180), (1, 256), (2, 256)):
        hist = cv2.calcHist([hsv], [channel], mask, [bins], [0, upper]).ravel()
        hist = hist / (hist.sum() + 1e-6)
        parts.append(np.sqrt(hist))
    vector = np.concatenate(parts).astype(np.float32)
    return vector / (np.linalg.norm(vector) + 1e-6)


_LBP_TABLE = None


def _uniform_lbp_table() -> np.ndarray:
    global _LBP_TABLE
    if _LBP_TABLE is None:
        table = np.zeros(256, np.uint8)
        for value in range(256):
            bits = [(value >> i) & 1 for i in range(8)]
            transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
            table[value] = transitions if transitions > 2 else int(bin(value).count("1"))
        _LBP_TABLE = table
    return _LBP_TABLE


def lbp_descriptor(image_u8: np.ndarray, grid: int = 6, size: int = 256) -> np.ndarray:
    """Uniform LBP (P=8, R=1) spatial histogram, 10 codes per grid cell."""
    x = cv2.resize(image_u8, (size, size), interpolation=cv2.INTER_AREA)
    center = x[1:-1, 1:-1]
    n = center.shape[0]
    code = np.zeros_like(center, dtype=np.uint8)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(offsets):
        neighbour = x[1 + dy : 1 + dy + n, 1 + dx : 1 + dx + n]
        code |= ((neighbour >= center).astype(np.uint8) << bit)
    code = _uniform_lbp_table()[code]
    cell_size = n // grid
    parts = []
    for gy in range(grid):
        for gx in range(grid):
            cell = code[gy * cell_size : (gy + 1) * cell_size, gx * cell_size : (gx + 1) * cell_size]
            hist = np.bincount(cell.ravel(), minlength=10).astype(np.float32)
            hist /= hist.sum() + 1e-6
            parts.append(np.sqrt(hist))
    vector = np.concatenate(parts).astype(np.float32)
    return vector / (np.linalg.norm(vector) + 1e-6)


def gabor_descriptor(image_u8: np.ndarray, size: int = 128, grid: int = 4) -> np.ndarray:
    """Gabor filter-bank energy descriptor (8 orientations, mean/std on 4x4 grid)."""
    x = cv2.resize(image_u8, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    cell = size // grid
    values = []
    for theta in np.arange(0, np.pi, np.pi / 8):
        kernel = cv2.getGaborKernel((15, 15), 3.0, float(theta), 8.0, 0.5, 0)
        response = cv2.filter2D(x, cv2.CV_32F, kernel)
        for gy in range(grid):
            for gx in range(grid):
                block = response[gy * cell : (gy + 1) * cell, gx * cell : (gx + 1) * cell]
                values.append(float(block.mean()))
                values.append(float(block.std()))
    vector = np.array(values, np.float32)
    return vector / (np.linalg.norm(vector) + 1e-6)


def compute_descriptors_for_record(record: dict, target_size: int = GLOBAL_SIZE) -> dict[str, np.ndarray]:
    inputs = prepare_global_inputs(record, target_size)
    enhanced = inputs["enhanced"]
    return {
        "hog": hog_descriptor(enhanced),
        "color": color_descriptor(inputs["bgr"], inputs["fov_mask"]),
        "lbp": lbp_descriptor(enhanced),
        "gabor": gabor_descriptor(enhanced),
    }


# ---------------------------------------------------------------------------
# Batch extraction & cache
# ---------------------------------------------------------------------------


def global_cache_path(dataset: str) -> Path:
    return GLOBAL_CACHE / f"{dataset}__global_features.npz"


def extract_global_features(dataset: str, index: pd.DataFrame, force: bool = False) -> Path:
    ensure_output_dirs()
    path = global_cache_path(dataset)
    if path.exists() and not force:
        return path
    rows = index.to_dict("records")
    buckets: dict[str, list[np.ndarray]] = {name: [] for name in DESCRIPTORS}
    image_ids = []
    for i, row in enumerate(rows, start=1):
        record = preprocess_record(
            row["path"],
            dataset,
            image_id=row["image_id"],
            target=WORK_SIZE,
            vessel_path=row["vessel_path"] if isinstance(row["vessel_path"], str) and row["vessel_path"] else None,
        )
        feats = compute_descriptors_for_record(record)
        for name in DESCRIPTORS:
            buckets[name].append(feats[name].astype(np.float32))
        image_ids.append(row["image_id"])
        if i % 40 == 0 or i == len(rows):
            print(f"[global/{dataset}] {i}/{len(rows)} images", flush=True)
    payload = {"image_ids": np.asarray(image_ids, dtype=object)}
    for name in DESCRIPTORS:
        payload[name] = np.stack(buckets[name]).astype(np.float32)
    np.savez_compressed(path, **payload)
    return path


def load_global_features(dataset: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    data = np.load(global_cache_path(dataset), allow_pickle=True)
    matrix = {name: data[name] for name in DESCRIPTORS}
    return data["image_ids"], matrix


def global_similarity(
    dataset: str,
    queries: pd.DataFrame,
    gallery: pd.DataFrame,
    descriptor: str,
) -> dict[str, np.ndarray]:
    """Cosine similarity between every query and gallery global descriptor."""
    image_ids, matrices = load_global_features(dataset)
    lookup = {str(image_id): pos for pos, image_id in enumerate(image_ids)}
    q_idx = [lookup[image_id] for image_id in queries["image_id"]]
    g_idx = [lookup[image_id] for image_id in gallery["image_id"]]
    q = matrices[descriptor][q_idx].astype(np.float32)
    g = matrices[descriptor][g_idx].astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-9
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
    score = q @ g.T
    return {
        "query_ids": queries["image_id"].to_numpy(dtype=object),
        "gallery_ids": gallery["image_id"].to_numpy(dtype=object),
        "query_eye": queries["eye_id"].to_numpy(dtype=object),
        "gallery_eye": gallery["eye_id"].to_numpy(dtype=object),
        "score": score.astype(np.float32),
    }
