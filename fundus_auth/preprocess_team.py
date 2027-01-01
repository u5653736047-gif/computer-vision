"""Bridge to the shared preprocessing pipeline (``preprocess/``, teammates' branch).

The team's deterministic preprocessing is the single source of truth for the
FOV mask, FOV-bbox cropping, resizing and CLAHE for both the traditional
(``preprocess/traditional``) and the deep (``preprocess/dl``) pipelines.  This
module only *reads* its outputs; nothing here re-implements or modifies the
team's preprocessing, so the deep keypoint slot can be compared with the other
algorithms on exactly the images the team produces.

Layout read (under ``FUNDUS_PROCESSED_ROOT`` or ``DATA_ROOT/processed``)::

    traditional/keypoint/<variant>/<DATASET>/<reference|test>/
        images/<stem>.png     green + CLAHE, long side 1024, outside FOV = 0
        masks/<stem>.png      FOV mask {0, 255}
        meta/<stem>.json      geometry + processing parameters
    dl/cache/size<size>/<DATASET>/<stem>.npz
        image (RGB) / green_clahe / fov_mask / [vessel_mask] / meta_json
    dl/cache/size<size>/stats.json
        train-only channel mean / std (used by training pipelines)

Our own index uses prefixed ids (``fire:A01_1``, ``vistel:vistel0_left_1``)
while the team manifest uses the bare file stem (``A01_1``); ``stem_of`` does
the conversion.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import DATA_ROOT
from .io_utils import imread

PROCESSED_ROOT = Path(
    os.environ.get("FUNDUS_PROCESSED_ROOT", str(DATA_ROOT / "processed"))
)
TEAM_DATASET_DIR = {"fire": "FIRE", "vistel": "Vistel"}

# Variants of the team's preprocessing that the deep keypoint experiment reads.
# ``channel`` says which array of the product is fed to the feature extractor:
#   enhanced   -> keypoint prep ``images/*.png`` (green + CLAHE, long side 1024)
#   green_clahe-> DL cache green channel (CLAHE), square size<size>
#   bgr        -> DL cache RGB image converted to OpenCV BGR order, square size<size>
TEAM_VARIANTS: dict[str, dict[str, Any]] = {
    "team_kp1024": {
        "source": "keypoint",
        "long_side": 1024,
        "channel": "enhanced",
        "label": "团队关键点预处理 1024",
        "desc": "preprocess/traditional/01_prepare_keypoint.py：FOV 掩码、外接框轻裁、长边 1024、绿通道 CLAHE",
    },
    "team_dl640_green": {
        "source": "dl_cache",
        "image_size": 640,
        "channel": "green_clahe",
        "label": "团队 DL 缓存 640 绿通道",
        "desc": "preprocess/dl/01_build_cache.py --image-size 640：FOV 掩码、裁剪、640、green_clahe",
    },
    "team_dl640_rgb": {
        "source": "dl_cache",
        "image_size": 640,
        "channel": "bgr",
        "label": "团队 DL 缓存 640 彩色",
        "desc": "preprocess/dl/01_build_cache.py --image-size 640：FOV 掩码、裁剪、640、RGB 转 BGR",
    },
}


def stem_of(image_id: str) -> str:
    """``fire:A01_1`` -> ``A01_1``; ``vistel:vistel0_left_1`` -> ``vistel0_left_1``."""
    return str(image_id).split(":", 1)[-1]


def team_dataset_dir(dataset: str) -> str:
    key = str(dataset).lower()
    if key not in TEAM_DATASET_DIR:
        raise ValueError(f"unknown dataset: {dataset!r}")
    return TEAM_DATASET_DIR[key]


def keypoint_variant_dir(long_side: int = 1024) -> Path:
    """Directory of the team keypoint prep variant whose name contains long<long_side>."""
    base = PROCESSED_ROOT / "traditional" / "keypoint"
    if not base.is_dir():
        raise FileNotFoundError(
            f"team keypoint preprocessing not found: {base}. "
            "Run: python preprocess/traditional/01_prepare_keypoint.py --dataset-root "
            f"{DATA_ROOT}"
        )
    hits = sorted(p for p in base.iterdir() if p.is_dir() and f"long{long_side}" in p.name)
    if not hits:
        raise FileNotFoundError(
            f"no keypoint variant with long side {long_side} under {base}; "
            f"available: {[p.name for p in base.iterdir() if p.is_dir()]}"
        )
    return hits[0]


def dl_cache_dir(image_size: int) -> Path:
    """Directory of the team DL cache for one square size."""
    path = PROCESSED_ROOT / "dl" / "cache" / f"size{int(image_size)}"
    if not path.is_dir():
        raise FileNotFoundError(
            f"team DL cache not found: {path}. "
            f"Run: python preprocess/dl/01_build_cache.py --dataset-root {DATA_ROOT} "
            f"--image-size {int(image_size)}"
        )
    return path


def dl_stats(image_size: int, dataset: str | None = None) -> dict[str, Any]:
    """Train-only normalisation statistics written by 02_compute_stats.py."""
    cache = dl_cache_dir(image_size)
    name = "stats.json" if dataset is None else f"stats_{dataset.lower()}.json"
    path = cache / name
    if not path.exists():
        raise FileNotFoundError(
            f"train-only statistics not found: {path}. "
            f"Run: python preprocess/dl/02_compute_stats.py --dataset-root {DATA_ROOT} "
            f"--image-size {int(image_size)}"
        )
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _keypoint_paths(long_side: int, dataset: str, stem: str, role: str) -> tuple[Path, Path]:
    root = keypoint_variant_dir(long_side) / team_dataset_dir(dataset) / role
    image_path = root / "images" / f"{stem}.png"
    mask_path = root / "masks" / f"{stem}.png"
    if not image_path.exists():
        raise FileNotFoundError(
            f"missing team keypoint image: {image_path} (role={role!r}, dataset={dataset!r})"
        )
    return image_path, mask_path


def load_team_record(
    variant: str,
    dataset: str,
    image_id: str,
    role: str,
) -> dict[str, Any]:
    """Load one image as a preprocess-style record from the team's outputs.

    Returns a dict compatible with ``extract_xfeat`` / ``extract_keypoints``:
    ``enhanced`` (uint8 HxW or HxWx3), ``fov_mask`` (uint8 {0, 255}),
    ``source_path`` and ``meta``.
    """
    if variant not in TEAM_VARIANTS:
        raise ValueError(f"unknown team variant: {variant!r}; choose from {sorted(TEAM_VARIANTS)}")
    spec = TEAM_VARIANTS[variant]
    stem = stem_of(image_id)
    ds_dir = team_dataset_dir(dataset)

    if spec["source"] == "keypoint":
        image_path, mask_path = _keypoint_paths(int(spec["long_side"]), dataset, stem, role)
        image = imread(image_path, cv2.IMREAD_GRAYSCALE)
        mask = imread(mask_path, cv2.IMREAD_GRAYSCALE) if mask_path.exists() else None
        if mask is not None:
            mask = np.ascontiguousarray(mask, dtype=np.uint8)
        meta_path = image_path.parent.parent / "meta" / f"{stem}.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        source_path = str(image_path)
    else:
        cache_dir = dl_cache_dir(int(spec["image_size"]))
        npz_path = cache_dir / ds_dir / f"{stem}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(
                f"missing team DL cache: {npz_path}. "
                f"Run: python preprocess/dl/01_build_cache.py --dataset-root {DATA_ROOT} "
                f"--image-size {int(spec['image_size'])}"
            )
        data = np.load(npz_path, allow_pickle=False)
        mask = np.ascontiguousarray(data["fov_mask"], dtype=np.uint8)
        if spec["channel"] == "green_clahe":
            image = np.ascontiguousarray(data["green_clahe"], dtype=np.uint8)
        elif spec["channel"] == "bgr":
            # The team cache stores RGB; OpenCV's XFeat expects BGR like every
            # cv2 detector, so convert here (explicit in the report).
            image = cv2.cvtColor(np.ascontiguousarray(data["image"]), cv2.COLOR_RGB2BGR)
        else:
            raise ValueError(f"unsupported DL cache channel: {spec['channel']!r}")
        raw_meta = data["meta_json"]
        meta = json.loads(str(raw_meta.item() if raw_meta.ndim == 0 else raw_meta))
        source_path = str(npz_path)

    return {
        "enhanced": np.ascontiguousarray(image),
        "fov_mask": mask,
        "meta": meta,
        "source_path": source_path,
        "variant": variant,
        "dataset": dataset,
        "image_id": image_id,
        "role": role,
    }


def team_input_summary() -> dict[str, Any]:
    """Small provenance record: which team preprocessing products exist."""
    summary: dict[str, Any] = {"processed_root": str(PROCESSED_ROOT), "variants": {}}
    for name, spec in TEAM_VARIANTS.items():
        entry: dict[str, Any] = {"spec": {k: v for k, v in spec.items() if k != "desc"}}
        try:
            if spec["source"] == "keypoint":
                entry["dir"] = str(keypoint_variant_dir(int(spec["long_side"])))
                entry["available"] = True
            else:
                entry["dir"] = str(dl_cache_dir(int(spec["image_size"])))
                entry["available"] = True
        except FileNotFoundError as exc:  # keep the summary usable before prep runs
            entry["available"] = False
            entry["error"] = str(exc)
        summary["variants"][name] = entry
    return summary
