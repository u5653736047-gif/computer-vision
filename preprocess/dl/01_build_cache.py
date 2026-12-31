"""深度学习管线：离线确定性缓存生成脚本。

对清单中的每张图执行确定性处理（只运行一次，可重复运行但结果一致）：
读 RGB → 取视野掩码（FIRE 用共享 mask，Vistel 按阈值计算）→
按视野外接框加 margin 裁剪 → 缩放到统一训练尺寸（--image-size 必填，不设默认值，
由深度学习组按模型输入分辨率与显存决定）→ 视野外置零 → 在视野外已置 0 的
绿通道上做 CLAHE → 再次把掩码外置 0 → 写出每图一个 npz（CLAHE 直方图含置 0 像素，
不是严格只在视野内统计）。

缓存位置：dataset/processed/dl/cache/size<训练尺寸>/<dataset>/<image_id>.npz
  image         uint8 RGB (H, W, 3)，原图缩放裁剪后的彩色图，视野外为 0
  green_clahe   uint8 (H, W)，绿通道 + CLAHE 后的图，视野外为 0
  fov_mask      uint8 {0, 255}
  vessel_mask   uint8 {0, 255}，仅 Vistel 有；FIRE 不写该键
  meta_json     几何参数与来源信息的 JSON 字符串（原图尺寸、fov_bbox、crop_box、
                scale_x/scale_y、输出尺寸、manifest split/group_id、landmarks_path）
同目录 params.json 记录全部生成参数；stats.json 由 02_compute_stats.py
仅基于 train split 计算，不在这里生成。
不解析关键点标注文件；test 与其它划分一样只做确定性缓存，不做随机增强。
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocess.common import fov, vessel
from preprocess.common.io_fundus import read_rgb
from preprocess.common.manifest import load_manifest
from preprocess.common.meta import (
    build_geometry_meta,
    dumps_compact,
    prepare_output_dir,
)
from preprocess.common.paths import DatasetLayout, DatasetLayoutError

try:
    import cv2
except ImportError:
    cv2 = None

DEFAULT_CLIP_LIMIT = 2.0
DEFAULT_TILE_GRID = 8
DEFAULT_MARGIN = 16
OPERATION_ORDER = [
    "fov_mask",
    "crop_by_fov_bbox_with_margin",
    "resize_to_image_size",
    "zero_outside_fov",
    "clahe_green_masked",
    "zero_outside_fov_after_clahe",
]


def apply_clahe(green: np.ndarray, clip_limit: float, tile_grid: int) -> np.ndarray:
    """对绿通道施加 CLAHE；调用方传入的绿通道视野外已置 0，再由调用方再次置零。"""
    if cv2 is None:
        raise ImportError("深度学习缓存生成需要 OpenCV (cv2)：请安装 opencv-python 或修复项目虚拟环境")
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid))
    )
    return clahe.apply(green)


def build_params(
    image_size: int, margin: int, clip_limit: float, tile_grid: int
) -> dict[str, object]:
    """生成写入 params.json 的完整参数记录。"""
    return {
        "pipeline": "dl",
        "cache_kind": "offline_deterministic",
        "image_size": int(image_size),
        "crop_margin": int(margin),
        "clip_limit": float(clip_limit),
        "tile_grid": int(tile_grid),
        "interpolation": {
            "image": "area_when_shrinking_else_linear",
            "mask": "nearest",
        },
        "zero_outside_fov": True,
        "clahe_note": "在视野外已置 0 的绿通道上做 CLAHE，随后再次置零；不是严格只在视野内统计",
        "vessel_threshold": int(vessel.VESSEL_THRESHOLD),
        "vessel_binarization": "gray > 127 -> 255",
        "mask_config": asdict(fov.DEFAULT_FOV_CONFIG),
        "cache_keys": {
            "all": ["image", "green_clahe", "fov_mask", "meta_json"],
            "Vistel_extra": ["vessel_mask"],
        },
        "npz_encoding": {
            "image": "uint8 RGB (H, W, 3)",
            "green_clahe": "uint8 (H, W)",
            "fov_mask": "uint8 {0, 255}",
            "vessel_mask": "uint8 {0, 255}（仅 Vistel）",
            "meta_json": "JSON 字符串（几何参数与来源信息）",
        },
        "operation_order": OPERATION_ORDER,
        "test_policy": "test 只生成确定性缓存，不做增强；stats.json 仅基于 train 计算",
    }


def save_cache_npz(
    path: str | Path,
    *,
    image: np.ndarray,
    green_clahe: np.ndarray,
    fov_mask: np.ndarray,
    meta: Mapping[str, Any],
    vessel_mask: np.ndarray | None = None,
) -> None:
    """校验数组形状/dtype 后写出一个样本的压缩 npz。"""
    img = np.asarray(image)
    green = np.asarray(green_clahe)
    mask = np.asarray(fov_mask)
    if img.dtype != np.uint8 or green.dtype != np.uint8 or mask.dtype != np.uint8:
        raise TypeError("缓存数组必须是 uint8")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"image 必须是 (H, W, 3)，实际形状 {img.shape}")
    height, width = img.shape[:2]
    if green.shape != (height, width):
        raise ValueError(f"green_clahe 形状 {green.shape} 与 image 尺寸 {(height, width)} 不一致")
    if mask.shape != (height, width):
        raise ValueError(f"fov_mask 形状 {mask.shape} 与 image 尺寸 {(height, width)} 不一致")
    arrays: dict[str, np.ndarray] = {
        "image": img,
        "green_clahe": green,
        "fov_mask": mask,
        "meta_json": np.array(dumps_compact(dict(meta))),
    }
    if vessel_mask is not None:
        vm = np.asarray(vessel_mask)
        if vm.dtype != np.uint8 or vm.shape != (height, width):
            raise ValueError(f"vessel_mask 必须是 uint8 且形状为 {(height, width)}，实际 {vm.shape}/{vm.dtype}")
        arrays["vessel_mask"] = vm
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        np.savez_compressed(handle, **arrays)


def process_row(
    layout: DatasetLayout,
    row: dict[str, object],
    cache_dir: Path,
    params: dict[str, object],
) -> None:
    """处理一行清单并写出对应的 npz 缓存。"""
    dataset = str(row["dataset"])
    source_split = str(row["source_split"])
    image_id = str(row["image_id"])
    size = int(params["image_size"])
    margin = int(params["crop_margin"])
    image_abs = layout.abs(str(row["image_path"]))
    image = read_rgb(image_abs)
    fov_mask = fov.get_fov_mask(
        layout, dataset, image_path=image_abs, config=fov.DEFAULT_FOV_CONFIG
    )
    bbox = fov.mask_bbox(fov_mask)

    vessel_mask: np.ndarray | None = None
    if dataset == "Vistel":
        vessel_maps = vessel.get_vessel_maps(layout, dataset, source_split, image_id)
        if vessel_maps is None:
            raise RuntimeError(f"Vistel 图像缺少血管图：{image_id}")
        vessel_gray, _ = vessel_maps
        transformed = vessel.transform_vistel_with_vessel(
            image, fov_mask, vessel_gray, bbox, margin, size, size
        )
        resized_image = np.asarray(transformed["image"])
        resized_mask = np.asarray(transformed["fov_mask"])
        crop_box = transformed["crop_box"]
        vessel_mask = fov.zero_outside_fov(np.asarray(transformed["vessel_mask"]), resized_mask)
    else:
        cropped_image, cropped_mask, crop_box = fov.crop_image_and_mask(
            image, fov_mask, bbox, margin=margin
        )
        resized_image, resized_mask = fov.resize_image_and_mask(
            cropped_image, cropped_mask, size, size
        )
    resized_image = fov.zero_outside_fov(resized_image, resized_mask)

    green = resized_image[:, :, 1]
    green_clahe = apply_clahe(green, float(params["clip_limit"]), int(params["tile_grid"]))
    green_clahe = fov.zero_outside_fov(green_clahe, resized_mask)

    meta = build_geometry_meta(
        dataset=dataset,
        image_id=image_id,
        source_split=source_split,
        split=str(row["split"]),
        original_width=int(row["original_width"]),
        original_height=int(row["original_height"]),
        fov_bbox=bbox,
        crop_box=crop_box,
        output_width=size,
        output_height=size,
        operation_order=OPERATION_ORDER,
        landmarks_path=str(row["landmarks_path"]),
        vessel_path=str(row["vessel_path"]),
        extra={
            "group_id": str(row["group_id"]),
            "image_path": str(row["image_path"]),
            "has_vessel_map": vessel_mask is not None,
            "mask_source": (
                "FIRE shared mask >=128"
                if dataset == "FIRE"
                else "Vistel computed (gray>15, close 0.01, largest contour)"
            ),
            "clahe": {
                "clip_limit": float(params["clip_limit"]),
                "tile_grid": int(params["tile_grid"]),
                "applied_to": "green channel (RGB index 1), masked outside fov at 0 before CLAHE and re-masked after",
            },
        },
    )
    save_cache_npz(
        cache_dir / dataset / f"{image_id}.npz",
        image=resized_image,
        green_clahe=green_clahe,
        fov_mask=resized_mask,
        meta=meta,
        vessel_mask=vessel_mask,
    )


def select_rows(
    rows: list[dict[str, object]], dataset: str, source_split: str, limit: int
) -> list[dict[str, object]]:
    """按数据集与原始划分筛选清单行；limit > 0 时只取前 limit 行。"""
    selected = [
        row
        for row in rows
        if (dataset == "all" or row["dataset"] == dataset)
        and (source_split == "all" or row["source_split"] == source_split)
    ]
    if limit > 0:
        selected = selected[:limit]
    return selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="深度学习管线离线确定性缓存生成脚本")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--image-size", type=int, required=True, help="统一训练尺寸（必填，如 512 或 768）")
    parser.add_argument("--dataset", choices=("all", "FIRE", "Vistel"), default="all")
    parser.add_argument("--source-split", choices=("all", "reference", "test"), default="all")
    parser.add_argument("--clip-limit", type=float, default=DEFAULT_CLIP_LIMIT)
    parser.add_argument("--tile-grid", type=int, default=DEFAULT_TILE_GRID)
    parser.add_argument("--margin", type=int, default=DEFAULT_MARGIN)
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 行（0 表示全部）")
    args = parser.parse_args(argv)

    if args.image_size <= 0 or args.clip_limit <= 0 or args.tile_grid < 1 or args.margin < 0 or args.limit < 0:
        print("参数非法：image-size/clip-limit/tile-grid 必须为正，margin/limit 不能为负")
        return 1

    layout = DatasetLayout.from_env(args.dataset_root)
    try:
        layout.validate()
    except DatasetLayoutError as exc:
        print(exc)
        return 1
    if cv2 is None:
        print("深度学习缓存生成需要 OpenCV (cv2)：请安装 opencv-python 或修复项目虚拟环境")
        return 1

    params = build_params(args.image_size, args.margin, args.clip_limit, args.tile_grid)
    try:
        cache_dir = prepare_output_dir(layout.dl_cache_dir(args.image_size), params)
    except ValueError as exc:
        print(exc)
        return 1

    rows = select_rows(load_manifest(layout), args.dataset, args.source_split, args.limit)
    for row in rows:
        process_row(layout, row, cache_dir, params)
    print(f"cache dir : {cache_dir}")
    print(f"processed : {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
