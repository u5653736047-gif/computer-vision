"""传统特征管线：关键点类确定性预处理脚本。

处理顺序：读 RGB → 取视野掩码（FIRE 用共享 mask，Vistel 按阈值计算）→
按视野外接框加 margin 轻裁（图与掩码用同一个夹紧裁剪框）→
长边缩放到指定尺寸（保持宽高比，面积插值；掩码最近邻）→ 视野外置零 →
在视野外已置 0 的绿通道上做 CLAHE（clipLimit 默认 2.0，网格默认 8×8）→
再次把掩码外置 0 → 写盘。注意：CLAHE 的直方图/分块包含已置 0 的视野外像素，
不是严格只在视野内统计。

默认不做模糊、锐化或重降噪（会抹掉细血管）。同一输入重复运行结果一致。
只记录几何参数，不解析关键点标注、不做坐标换算（由算法组负责）。

输出目录：dataset/processed/traditional/keypoint/<variant>/<dataset>/<source_split>/
  images/<image_id>.png   增强图（CLAHE 后的绿通道）
  green/<image_id>.png    未做 CLAHE 的裁剪缩放绿通道
  masks/<image_id>.png    视野掩码 {0, 255}
  meta/<image_id>.json    几何参数与处理信息
variant 名称包含全部影响输出的参数：模式、long_side、clipLimit、网格、margin、
插值方式；同名目录已存在且 params.json 不一致时报错，不覆盖。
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
    write_png,
)
from preprocess.common.paths import DatasetLayout, DatasetLayoutError

try:
    import cv2
except ImportError:
    cv2 = None

DEFAULT_LONG_SIDE = 1024
DEFAULT_CLIP_LIMIT = 2.0
DEFAULT_TILE_GRID = 8
DEFAULT_MARGIN = 16
OPERATION_ORDER = [
    "fov_mask",
    "crop_by_fov_bbox_with_margin",
    "resize_long_side",
    "zero_outside_fov",
    "clahe_green_masked",
    "zero_outside_fov_after_clahe",
]


def target_size(width: int, height: int, long_side: int) -> tuple[int, int]:
    """按长边缩放到 long_side，保持宽高比，返回 (out_width, out_height)。"""
    if width <= 0 or height <= 0 or long_side <= 0:
        raise ValueError(f"尺寸参数必须为正：{(width, height)} -> {long_side}")
    if height >= width:
        out_h = int(long_side)
        out_w = max(1, int(round(width * long_side / height)))
    else:
        out_w = int(long_side)
        out_h = max(1, int(round(height * long_side / width)))
    return out_w, out_h


def build_variant_name(long_side: int, clip_limit: float, tile_grid: int, margin: int) -> str:
    """生成覆盖全部影响输出参数的 variant 名称。"""
    return (
        f"green_clahe_long{int(long_side)}_clip{fmt_number(clip_limit)}"
        f"_grid{int(tile_grid)}_m{int(margin)}_area"
    )


def build_params(long_side: int, clip_limit: float, tile_grid: int, margin: int) -> dict[str, object]:
    """生成写入 params.json 的完整参数记录。"""
    return {
        "feature_class": "keypoint",
        "mode": "green_clahe",
        "long_side": int(long_side),
        "clip_limit": float(clip_limit),
        "tile_grid": int(tile_grid),
        "crop_margin": int(margin),
        "interpolation": "area",
        "color_channel": "green (RGB index 1)",
        "zero_outside_fov": True,
        "clahe_applied": True,
        "clahe_note": "在视野外已置 0 的绿通道上做 CLAHE，随后再次置零；不是严格只在视野内统计",
        "outputs": ["images", "green", "masks", "meta"],
        "operation_order": OPERATION_ORDER,
        "mask_config": asdict(fov.DEFAULT_FOV_CONFIG),
    }


def apply_clahe(green: np.ndarray, clip_limit: float, tile_grid: int) -> np.ndarray:
    """对绿通道施加 CLAHE；调用方传入的绿通道视野外已置 0，再由调用方再次置零。"""
    if cv2 is None:
        raise ImportError("关键点预处理需要 OpenCV (cv2)：请安装 opencv-python 或修复项目虚拟环境")
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid))
    )
    return clahe.apply(green)


def _join_rel(*parts: str) -> str:
    return "/".join(parts)


def process_row(
    layout: DatasetLayout,
    row: dict[str, object],
    variant_name: str,
    variant_dir: Path,
    params: dict[str, object],
) -> None:
    """处理一行清单并写出 enhanced/green/mask/meta 四个文件。"""
    dataset = str(row["dataset"])
    source_split = str(row["source_split"])
    image_id = str(row["image_id"])
    image_abs = layout.abs(str(row["image_path"]))
    image = read_rgb(image_abs)
    fov_mask = fov.get_fov_mask(
        layout, dataset, image_path=image_abs, config=fov.DEFAULT_FOV_CONFIG
    )
    bbox = fov.mask_bbox(fov_mask)
    margin = int(params["crop_margin"])
    cropped_image, cropped_mask, crop_box = fov.crop_image_and_mask(
        image, fov_mask, bbox, margin=margin
    )
    cropped_green = cropped_image[:, :, 1]
    out_w, out_h = target_size(
        cropped_green.shape[1], cropped_green.shape[0], int(params["long_side"])
    )
    green_resized, mask_resized = fov.resize_image_and_mask(
        cropped_green, cropped_mask, out_w, out_h
    )
    green_masked = fov.zero_outside_fov(green_resized, mask_resized)
    enhanced = apply_clahe(green_masked, float(params["clip_limit"]), int(params["tile_grid"]))
    enhanced = fov.zero_outside_fov(enhanced, mask_resized)

    base = variant_dir / dataset / source_split
    write_png(base / "images" / f"{image_id}.png", enhanced)
    write_png(base / "green" / f"{image_id}.png", green_masked)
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
        output_width=out_w,
        output_height=out_h,
        operation_order=OPERATION_ORDER,
        landmarks_path=str(row["landmarks_path"]),
        vessel_path="",
        extra={
            "feature_class": "keypoint",
            "variant": variant_name,
            "mask_source": (
                "FIRE shared mask >=128"
                if dataset == "FIRE"
                else "Vistel computed (gray>15, close 0.01, largest contour)"
            ),
            "clahe": {
                "clip_limit": float(params["clip_limit"]),
                "tile_grid": int(params["tile_grid"]),
                "applied_to": "绿通道在视野外已置 0 后做 CLAHE，随后再次把掩码外置 0（直方图含置 0 像素）",
            },
            "files": {
                "enhanced": _join_rel("images", f"{image_id}.png"),
                "green": _join_rel("green", f"{image_id}.png"),
                "mask": _join_rel("masks", f"{image_id}.png"),
            },
            "encoding": {"images": "uint8 2-D", "green": "uint8 2-D", "masks": "uint8 {0,255}"},
        },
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
    parser = argparse.ArgumentParser(description="关键点类确定性预处理脚本（绿通道 + 轻裁 + CLAHE + 掩码外置零）")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--dataset", choices=("all", "FIRE", "Vistel"), default="all")
    parser.add_argument("--source-split", choices=("all", "reference", "test"), default="all")
    parser.add_argument("--long-side", type=int, default=DEFAULT_LONG_SIDE)
    parser.add_argument("--clip-limit", type=float, default=DEFAULT_CLIP_LIMIT)
    parser.add_argument("--tile-grid", type=int, default=DEFAULT_TILE_GRID)
    parser.add_argument("--margin", type=int, default=DEFAULT_MARGIN)
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 行（0 表示全部）")
    args = parser.parse_args(argv)

    if args.long_side <= 0 or args.clip_limit <= 0 or args.tile_grid < 1 or args.margin < 0 or args.limit < 0:
        print("参数非法：long-side/clip-limit/tile-grid 必须为正，margin/limit 不能为负")
        return 1

    layout = DatasetLayout.from_env(args.dataset_root)
    try:
        layout.validate()
    except DatasetLayoutError as exc:
        print(exc)
        return 1
    if cv2 is None:
        print("关键点预处理需要 OpenCV (cv2)：请安装 opencv-python 或修复项目虚拟环境")
        return 1

    variant_name = build_variant_name(args.long_side, args.clip_limit, args.tile_grid, args.margin)
    params = build_params(args.long_side, args.clip_limit, args.tile_grid, args.margin)
    try:
        variant_dir = prepare_output_dir(
            layout.traditional_variant_dir("keypoint", variant_name), params
        )
    except ValueError as exc:
        print(exc)
        return 1

    rows = select_rows(load_manifest(layout), args.dataset, args.source_split, args.limit)
    for row in rows:
        process_row(layout, row, variant_name, variant_dir, params)
    print(f"keypoint variant: {variant_name}")
    print(f"output          : {variant_dir}")
    print(f"processed       : {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
