"""读取预处理后的关键点数据集与对齐的血管图。

输入来自 preprocess/traditional/01_prepare_keypoint.py 的输出：
dataset/processed/traditional/keypoint/<variant>/<dataset>/<source_split>/
  images/<image_id>.png   CLAHE 增强的绿通道图
  masks/<image_id>.png    视野掩码 {0, 255}
  meta/<image_id>.json    几何参数（crop_box、output_width/height 等）

Vistel 的血管图仍从原始数据读取（vessel_path），再用 meta 里的 crop_box 与
输出尺寸裁剪缩放到与增强图同一几何，保证 M2 的血管关键点与图像对齐。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from preprocess.common import fov
from preprocess.common.io_fundus import read_gray
from preprocess.common.paths import DatasetLayout
from preprocess.common.vessel import binarize_vessel_map

DEFAULT_VARIANT = "green_clahe_long1024_clip2_grid8_m16_area"


@dataclass(frozen=True)
class ProcessedSample:
    """一张预处理后的图片及其视野掩码、对齐血管图（仅 Vistel）与 meta。"""

    dataset: str
    image_id: str
    source_split: str
    image: np.ndarray
    mask: np.ndarray
    vessel: np.ndarray | None
    meta: dict[str, object]


def resolve_variant_dir(layout: DatasetLayout, variant: str = DEFAULT_VARIANT) -> Path:
    """返回关键点预处理 variant 目录，不存在时给出运行提示。"""
    variant_dir = layout.traditional_variant_dir("keypoint", variant)
    if not variant_dir.is_dir():
        raise FileNotFoundError(
            f"keypoint preprocessed variant not found: {variant_dir}; "
            "run preprocess/traditional/01_prepare_keypoint.py first"
        )
    return variant_dir


def _split_dirs(
    layout: DatasetLayout, variant: str, dataset: str, source_split: str
) -> tuple[Path, Path, Path]:
    base = resolve_variant_dir(layout, variant) / dataset / source_split
    return base / "images", base / "masks", base / "meta"


def load_processed_image(
    layout: DatasetLayout,
    dataset: str,
    source_split: str,
    image_id: str,
    variant: str = DEFAULT_VARIANT,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """读取一张预处理后的增强图、视野掩码与几何 meta。"""
    images_dir, masks_dir, meta_dir = _split_dirs(layout, variant, dataset, source_split)
    image_path = images_dir / f"{image_id}.png"
    mask_path = masks_dir / f"{image_id}.png"
    meta_path = meta_dir / f"{image_id}.json"
    for path in (image_path, mask_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"preprocessed image missing: {path}; "
                "run preprocess/traditional/01_prepare_keypoint.py first"
            )
    image = read_gray(image_path)
    mask = read_gray(mask_path)
    if image.shape != mask.shape:
        raise ValueError(
            f"image/mask shape mismatch for {image_id}: {image.shape} vs {mask.shape}"
        )
    if not mask.any():
        raise ValueError(f"empty FOV mask for {image_id}: {mask_path}")
    meta: dict[str, object] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return image, mask, meta


def _aligned_vessel_map(
    vessel_path: Path,
    meta: dict[str, object],
    image_id: str,
    expected_shape: tuple[int, ...],
) -> np.ndarray:
    """把原始分辨率的 Vistel 血管图按预处理几何裁剪缩放为二值图 {0,255}。"""
    gray = read_gray(vessel_path)
    crop_box = meta.get("crop_box")
    out_w = meta.get("output_width")
    out_h = meta.get("output_height")
    if not (isinstance(crop_box, (list, tuple)) and len(crop_box) == 4 and out_w and out_h):
        raise ValueError(f"preprocess meta for {image_id} lacks crop_box/output size")
    box = tuple(int(value) for value in crop_box)
    binary = binarize_vessel_map(gray)
    cropped_gray = fov.crop_array(gray, box)
    cropped_binary = fov.crop_array(binary, box)
    _, resized_binary = fov.resize_image_and_mask(
        cropped_gray, cropped_binary, int(out_w), int(out_h)
    )
    if resized_binary.shape != expected_shape:
        raise ValueError(
            f"vessel map shape {resized_binary.shape} != processed image shape "
            f"{expected_shape} for {image_id}"
        )
    return resized_binary


def load_processed_sample(
    layout: DatasetLayout,
    dataset: str,
    source_split: str,
    image_id: str,
    *,
    vessel_path: str | Path | None = None,
    variant: str = DEFAULT_VARIANT,
) -> ProcessedSample:
    """读取一张预处理样本；Vistel 需要传入原始血管图路径。"""
    image, mask, meta = load_processed_image(layout, dataset, source_split, image_id, variant)
    vessel = None
    if dataset == "Vistel":
        if vessel_path is None or not str(vessel_path).strip():
            raise FileNotFoundError(f"Vistel vessel map path is required for {image_id}")
        vessel = _aligned_vessel_map(Path(vessel_path), meta, image_id, image.shape)
    return ProcessedSample(
        dataset=dataset,
        image_id=image_id,
        source_split=source_split,
        image=image,
        mask=mask,
        vessel=vessel,
        meta=meta,
    )


def load_manifest_sample(
    layout: DatasetLayout,
    row: dict[str, object],
    variant: str = DEFAULT_VARIANT,
) -> ProcessedSample:
    """按 manifest 行读取预处理样本。"""
    vessel_rel = str(row.get("vessel_path") or "").strip()
    vessel_path = layout.abs(vessel_rel) if vessel_rel else None
    return load_processed_sample(
        layout,
        str(row["dataset"]),
        str(row["source_split"]),
        str(row["image_id"]),
        vessel_path=vessel_path,
        variant=variant,
    )
