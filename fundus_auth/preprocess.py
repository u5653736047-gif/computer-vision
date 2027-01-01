"""Image preprocessing shared by the keypoint and global-feature slots.

Each image is converted into the record format expected by the team's
``augment.py``::

    {
      "enhanced":  uint8 HxW  CLAHE-enhanced green channel (vessels strongest),
      "green":     uint8 HxW  raw green channel inside the FOV,
      "fov_mask":  uint8 HxW  1 inside the circular field of view,
      "vessel_mask": uint8 HxW binary vessel mask (Vistel GT, zeros for FIRE),
      "bgr":       uint8 HxWx3 resized colour image (for colour descriptors),
      "metadata":  {...}       provenance + geometry for augment.py,
    }

The working resolution is 768x768, matching ``augment.AUGMENTATION_PLAN``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import WORK_SIZE
from .io_utils import imread


def build_fov_mask(gray: np.ndarray, threshold: int = 10) -> np.ndarray:
    """Return a filled binary mask of the retinal field of view."""
    binary = (gray > threshold).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.ones_like(binary, dtype=np.uint8)
    largest = max(contours, key=cv2.contourArea)
    mask = np.zeros_like(binary, dtype=np.uint8)
    cv2.drawContours(mask, [largest], -1, 1, thickness=-1)
    return mask


def _clahe_green(green: np.ndarray, fov_mask: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    enhanced = clahe.apply(green)
    enhanced[fov_mask == 0] = 0
    return enhanced


def preprocess_record(
    path: str | Path,
    dataset: str,
    *,
    image_id: str = "",
    target: int = WORK_SIZE,
    vessel_path: str | Path | None = None,
    compute_vessel: bool = False,
) -> dict[str, Any]:
    """Load one image and build the preprocessed record.

    Parameters
    ----------
    path : image path (JPEG/PNG; Unicode-safe)
    dataset : ``"fire"`` or ``"vistel"`` (stored in metadata)
    target : working size (square resize, INTER_AREA)
    vessel_path : optional binary vessel mask (Vistel ground truth)
    compute_vessel : if True and no mask is supplied, extract a rough vessel
        map with a morphological black-hat (used for descriptor variants).
    """
    bgr = imread(path, cv2.IMREAD_COLOR)
    height, width = bgr.shape[:2]
    bgr = cv2.resize(bgr, (int(target), int(target)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    fov_mask = build_fov_mask(gray)
    ys, xs = np.nonzero(fov_mask)
    if xs.size:
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    else:
        bbox = [0, 0, int(target), int(target)]

    green = bgr[:, :, 1].copy()
    green[fov_mask == 0] = 0
    enhanced = _clahe_green(green, fov_mask)

    vessel_mask = np.zeros((target, target), dtype=np.uint8)
    vessel_source = "none"
    if vessel_path:
        vessel_raw = imread(vessel_path, cv2.IMREAD_GRAYSCALE)
        vessel_raw = cv2.resize(vessel_raw, (int(target), int(target)), interpolation=cv2.INTER_NEAREST)
        vessel_mask = (vessel_raw > 127).astype(np.uint8)
        vessel_mask[fov_mask == 0] = 0
        vessel_source = "ground_truth_mask"
    elif compute_vessel:
        vessel_mask = extract_vessel_map(green, fov_mask, target=target)
        vessel_source = "blackhat"

    metadata = {
        "dataset": str(dataset),
        "image_id": image_id or Path(path).stem,
        "source_path": str(path).replace("\\", "/"),
        "original_width": int(width),
        "original_height": int(height),
        "working_size": int(target),
        "fov_bbox_x0": bbox[0],
        "fov_bbox_y0": bbox[1],
        "fov_bbox_x1": bbox[2],
        "fov_bbox_y1": bbox[3],
        "fov_pixels": int(fov_mask.sum()),
        "vessel_source": vessel_source,
    }
    return {
        "enhanced": enhanced,
        "green": green,
        "fov_mask": fov_mask.astype(np.uint8),
        "vessel_mask": vessel_mask.astype(np.uint8),
        "bgr": bgr,
        "metadata": metadata,
    }


def extract_vessel_map(green: np.ndarray, fov_mask: np.ndarray, target: int = 768) -> np.ndarray:
    """Rough vessel map for FIRE (which has no vessel ground truth).

    Morphological black-hat highlights thin dark structures (vessels) on the
    brighter retinal background.  A hysteresis-free fixed relative threshold
    is used so the output is deterministic.  This is *only* used by the
    optional vessel-descriptor variant, never by the main results.
    """
    kernel_size = max(9, int(round(target * 0.032)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    blackhat = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
    blackhat = cv2.GaussianBlur(blackhat, (0, 0), 1.2)
    inside = fov_mask > 0
    reference = float(np.percentile(blackhat[inside], 95)) if inside.any() else 1.0
    mask = (blackhat > 0.22 * max(reference, 1.0)) & inside
    return mask.astype(np.uint8)


def prepare_global_inputs(record: dict[str, Any], size: int) -> dict[str, np.ndarray]:
    """Downsample a 768 record to the resolution used by global descriptors."""
    enhanced = cv2.resize(record["enhanced"], (size, size), interpolation=cv2.INTER_AREA)
    bgr = cv2.resize(record["bgr"], (size, size), interpolation=cv2.INTER_AREA)
    fov = cv2.resize(record["fov_mask"], (size, size), interpolation=cv2.INTER_NEAREST)
    vessel = cv2.resize(record["vessel_mask"], (size, size), interpolation=cv2.INTER_NEAREST)
    return {"enhanced": enhanced, "bgr": bgr, "fov_mask": fov, "vessel_mask": vessel}


def detect_optic_disc(enhanced: np.ndarray, fov_mask: np.ndarray) -> tuple[int, int]:
    """Coarse optic-disc localisation used only by the geometric-normalisation
    ablation of the global slot.

    Score = z-scored compact brightness (DoG) + z-scored local vessel density
    (black-hat energy).  Returns the (x, y) pixel of the maximum inside the
    eroded FOV.  Errors of this detector are analysed in the report; it is not
    used by the keypoint or the main global pipeline.
    """
    green = enhanced
    h, w = green.shape
    g = green.astype(np.float32)
    fov_bool = fov_mask > 0
    dist = cv2.distanceTransform(fov_mask.astype(np.uint8), cv2.DIST_L2, 5)
    inner = (dist > 0.026 * min(h, w)) & fov_bool
    if not inner.any():
        inner = fov_bool
    small = cv2.GaussianBlur(g, (0, 0), max(1.0, 0.016 * h))
    large = cv2.GaussianBlur(g, (0, 0), max(1.0, 0.08 * h))
    dog = small - large
    dz = (dog - dog[inner].mean()) / (dog[inner].std() + 1e-6)
    kernel_size = max(9, int(round(h * 0.032)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    blackhat = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
    density = cv2.GaussianBlur(blackhat, (0, 0), max(1.0, 0.024 * h))
    vz = (density - density[inner].mean()) / (density[inner].std() + 1e-6)
    score = np.where(inner, dz + vz, -1e9)
    y, x = np.unravel_index(int(np.argmax(score)), score.shape)
    return int(x), int(y)
