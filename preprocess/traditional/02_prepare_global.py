"""传统特征管线：全局图像特征类确定性预处理脚本。

处理顺序：读 RGB → 取视野掩码 → 按视野外接框加 margin 轻裁 →
缩放到固定尺寸（默认 384×384，面积插值；掩码最近邻）→ 视野外置 0 → 按模式输出：
  green_raw     绿通道，视野外置 0，uint8 PNG
  green_clahe   在视野外已置 0 的绿通道上做 CLAHE（clipLimit 默认 2.0，网格默认 8×8），
                随后再次把掩码外置 0，uint8 PNG；直方图含置 0 像素，非严格视野内统计
  green_zscore  视野内逐图 z-score（float32 NPY，视野外为 0.0；每图 mean/std 记入 meta）
不做随机增强、不模糊、不做特征向量 L2 归一化（属于特征提取侧）。
只记录几何参数，不解析标注、不做坐标换算。
输出目录：dataset/processed/traditional/global/<variant>/<dataset>/<source_split>/
  images/<image_id>.png（或 .npy）  masks/<image_id>.png  meta/<image_id>.json
variant 名称包含模式、尺寸、margin、插值方式以及 CLAHE 参数。
多通道色彩空间（LAB/HSV）本轮未实现：若算法需要，应另存 .npy 并在 params/meta 写明
color_space 与通道顺序。
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocess.common import fov
from preprocess.common.io_fundus import read_rgb
from preprocess.common.manifest import load_manifest
from preprocess.common.meta import (
    build_geometry_meta,
    fmt_number,
    prepare_output_dir,
    write_json,
    write_npy,
    write_png,
)
from preprocess.common.paths import DatasetLayout, DatasetLayoutError

try:
    import cv2
except ImportError:
    cv2 = None

DEFAULT_SIZE = 384
DEFAULT_CLIP_LIMIT = 2.0
DEFAULT_TILE_GRID = 8
DEFAULT_MARGIN = 16
MODES = ("green_raw", "green_clahe", "green_zscore")


def build_variant_name(mode: str, size: int, clip_limit: float, tile_grid: int, margin: int) -> str:
    """生成覆盖全部影响输出参数的 variant 名称。"""
    if mode == "green_clahe":
        return (
            f"green_clahe_size{int(size)}_clip{fmt_number(clip_limit)}"
            f"_grid{int(tile_grid)}_m{int(margin)}_area"
        )
    if mode in ("green_raw", "green_zscore"):
        return f"{mode}_size{int(size)}_m{int(margin)}_area"
    raise ValueError(f"未知模式 {mode!r}，可选：{MODES}")


def _operation_order(mode: str) -> list[str]:
    order = [
        "fov_mask",
        "crop_by_fov_bbox_with_margin",
        "resize_fixed_size",
        "zero_outside_fov",
    ]
    if mode == "green_clahe":
        order.extend(["clahe_green_masked", "zero_outside_fov_after_clahe"])
    elif mode == "green_zscore":
        order.append("zscore_inside_fov")
    return order


def build_params(
    mode: str, size: int, clip_limit: float, tile_grid: int, margin: int
) -> dict[str, object]:
    """生成写入 params.json 的完整参数记录。"""
    params: dict[str, object] = {
        "feature_class": "global",
        "mode": mode,
        "size": int(size),
        "crop_margin": int(margin),
        "interpolation": "area",
        "color_channel": "green (RGB index 1)",
        "zero_outside_fov": True,
        "outputs": ["images", "masks", "meta"],
        "operation_order": _operation_order(mode),
        "mask_config": asdict(fov.DEFAULT_FOV_CONFIG),
    }
    if mode == "green_clahe":
        params["clip_limit"] = float(clip_limit)
        params["tile_grid"] = int(tile_grid)
        params["clahe_note"] = "在视野外已置 0 的绿通道上做 CLAHE，随后再次置零；不是严格只在视野内统计"
        params["encoding"] = {"type": "png", "dtype": "uint8", "range": "[0, 255]", "outside_fov": 0}
    elif mode == "green_zscore":
        params["encoding"] = {
            "type": "npy",
            "dtype": "float32",
            "encoding": "逐图视野内 z-score；视野外为 0.0，统计量记在每张图的 meta 中",
        }
    else:
        params["encoding"] = {"type": "png", "dtype": "uint8", "range": "[0, 255]", "outside_fov": 0}
    return params


def apply_clahe(green: np.ndarray, clip_limit: float, tile_grid: int) -> np.ndarray:
    """对绿通道施加 CLAHE；调用方传入的绿通道视野外已置 0，再由调用方再次置零。"""
    if cv2 is None:
        raise ImportError("全局特征预处理需要 OpenCV (cv2)：请安装 opencv-python 或修复项目虚拟环境")
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid))
    )
    return clahe.apply(green)


def zscore_inside_fov(green: np.ndarray, fov_mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    """在视野内计算逐图 z-score，返回 (float32 数组, 均值, 标准差)。

    视野外固定为 0.0；标准差为 0 时记 1.0 并在调用方通过返回值/日志体现。
    """
    inside = np.asarray(fov_mask) > 0
    if inside.shape != green.shape:
        raise ValueError(f"掩码形状 {inside.shape} 与绿通道形状 {green.shape} 不一致")
    if not inside.any():
        raise ValueError("视野掩码没有前景像素，无法计算 z-score")
    values = green[inside].astype(np.float64)
    mean = float(values.mean())
    std = float(values.std())
    if std == 0.0:
        std = 1.0
    result = np.zeros(green.shape, dtype=np.float32)
    result[inside] = ((values - mean) / std).astype(np.float32)
    return result, mean, std


def process_row(
    layout: DatasetLayout,
    row: dict[str, object],
    variant_name: str,
    variant_dir: Path,
    params: dict[str, object],
) -> None:
    """处理一行清单并写出图像、掩码和 meta。"""
    dataset = str(row["dataset"])
    source_split = str(row["source_split"])
    image_id = str(row["image_id"])
    mode = str(params["mode"])
    size = int(params["size"])
    image_abs = layout.abs(str(row["image_path"]))
    image = read_rgb(image_abs)
    fov_mask = fov.get_fov_mask(
        layout, dataset, image_path=image_abs, config=fov.DEFAULT_FOV_CONFIG
    )
    bbox = fov.mask_bbox(fov_mask)
    cropped_image, cropped_mask, crop_box = fov.crop_image_and_mask(
        image, fov_mask, bbox, margin=int(params["crop_margin"])
    )
    cropped_green = cropped_image[:, :, 1]
    green_resized, mask_resized = fov.resize_image_and_mask(
        cropped_green, cropped_mask, size, size
    )
    green_masked = fov.zero_outside_fov(green_resized, mask_resized)

    base = variant_dir / dataset / source_split
    meta_extra: dict[str, object] = {
        "feature_class": "global",
        "mode": mode,
        "variant": variant_name,
        "mask_source": (
            "FIRE shared mask >=128"
            if dataset == "FIRE"
            else "Vistel computed (gray>15, close 0.01, largest contour)"
        ),
    }
    if mode == "green_raw":
        write_png(base / "images" / f"{image_id}.png", green_masked)
        meta_extra["files"] = {
            "image": f"images/{image_id}.png",
            "mask": f"masks/{image_id}.png",
        }
        meta_extra["encoding"] = {"dtype": "uint8", "range": "[0, 255]", "outside_fov": 0}
    elif mode == "green_clahe":
        enhanced = apply_clahe(green_masked, float(params["clip_limit"]), int(params["tile_grid"]))
        enhanced = fov.zero_outside_fov(enhanced, mask_resized)
        write_png(base / "images" / f"{image_id}.png", enhanced)
        meta_extra["files"] = {
            "image": f"images/{image_id}.png",
            "mask": f"masks/{image_id}.png",
        }
        meta_extra["clahe"] = {
            "clip_limit": float(params["clip_limit"]),
            "tile_grid": int(params["tile_grid"]),
            "applied_to": "绿通道在视野外已置 0 后做 CLAHE，随后再次把掩码外置 0（直方图含置 0 像素）",
        }
        meta_extra["encoding"] = {"dtype": "uint8", "range": "[0, 255]", "outside_fov": 0}
    elif mode == "green_zscore":
        z, mean, std = zscore_inside_fov(green_masked, mask_resized)
        write_npy(base / "images" / f"{image_id}.npy", z)
        meta_extra["files"] = {
            "image": f"images/{image_id}.npy",
            "mask": f"masks/{image_id}.png",
        }
        meta_extra["zscore"] = {"mean": mean, "std": std, "ddof": 0, "computed_inside": "fov_mask > 0"}
        meta_extra["encoding"] = {"dtype": "float32", "outside_fov": 0.0}
    else:
        raise ValueError(f"未知模式 {mode!r}")

    write_png(base / "masks" / f"{image_id}.png", mask_resized)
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
        operation_order=_operation_order(mode),
        landmarks_path=str(row["landmarks_path"]),
        vessel_path="",
        extra=meta_extra,
    )
    write_json(base / "meta" / f"{image_id}.json", meta)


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
    parser = argparse.ArgumentParser(description="全局图像特征类确定性预处理脚本")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--dataset", choices=("all", "FIRE", "Vistel"), default="all")
    parser.add_argument("--source-split", choices=("all", "reference", "test"), default="all")
    parser.add_argument("--mode", choices=MODES, default="green_clahe")
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--clip-limit", type=float, default=DEFAULT_CLIP_LIMIT)
    parser.add_argument("--tile-grid", type=int, default=DEFAULT_TILE_GRID)
    parser.add_argument("--margin", type=int, default=DEFAULT_MARGIN)
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 行（0 表示全部）")
    args = parser.parse_args(argv)

    if args.size <= 0 or args.clip_limit <= 0 or args.tile_grid < 1 or args.margin < 0 or args.limit < 0:
        print("参数非法：size/clip-limit/tile-grid 必须为正，margin/limit 不能为负")
        return 1

    layout = DatasetLayout.from_env(args.dataset_root)
    try:
        layout.validate()
    except DatasetLayoutError as exc:
        print(exc)
        return 1
    if cv2 is None:
        print("全局特征预处理需要 OpenCV (cv2)：请安装 opencv-python 或修复项目虚拟环境")
        return 1

    variant_name = build_variant_name(
        args.mode, args.size, args.clip_limit, args.tile_grid, args.margin
    )
    params = build_params(args.mode, args.size, args.clip_limit, args.tile_grid, args.margin)
    try:
        variant_dir = prepare_output_dir(
            layout.traditional_variant_dir("global", variant_name), params
        )
    except ValueError as exc:
        print(exc)
        return 1

    rows = select_rows(load_manifest(layout), args.dataset, args.source_split, args.limit)
    for row in rows:
        process_row(layout, row, variant_name, variant_dir, params)
    print(f"global variant: {variant_name}")
    print(f"output        : {variant_dir}")
    print(f"processed     : {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
