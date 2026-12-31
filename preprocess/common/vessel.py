"""Vistel 血管图读取、同步缩放与二值化辅助函数。

Vistel 每张彩照都有一张同名血管图（PNG，模式均为 L，198 张尺寸全部与彩照一致，
取值为 0–255 灰度）。按阈值 127（灰度 > 127 视为血管前景）统计全图前景占比：
中位数 6.95%，范围 4.39%–8.68%，与数据文档口径一致；若用 >=127 会略高
（中位数 6.98%）。FIRE 没有官方血管图，统一返回 None，调用方必须处理 None。

约定：灰度版保持原图 0–255 的 uint8；二值版为 uint8 {0, 255}，255 表示血管。
血管图与彩照、视野掩码必须使用同一个裁剪框和同一输出尺寸：裁剪复用
fov.crop_image_and_mask 返回的夹紧框，缩放统一走 fov.resize_image_and_mask
（彩照和灰度图用面积/线性插值，掩码用最近邻），视野外区域可用
fov.zero_outside_fov 置 0。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocess.common import fov
from preprocess.common.io_fundus import image_size, read_gray
from preprocess.common.paths import DatasetLayout

VESSEL_THRESHOLD = 127
VESSEL_FOREGROUND = 255
VESSEL_BACKGROUND = 0


def binarize_vessel_map(
    gray: np.ndarray, threshold: int = VESSEL_THRESHOLD
) -> np.ndarray:
    """把血管灰度图二值化为 uint8 {0, 255}：灰度 > threshold 的像素记为血管。"""
    array = np.asarray(gray)
    if array.ndim != 2:
        raise ValueError(f"血管图必须是二维数组，实际形状 {array.shape}")
    if not 0 <= int(threshold) < 255:
        raise ValueError(f"threshold 必须在 [0, 255) 内，实际为 {threshold}")
    return np.where(array > int(threshold), VESSEL_FOREGROUND, VESSEL_BACKGROUND).astype(
        np.uint8
    )


def load_vistel_vessel(
    layout: DatasetLayout,
    source_split: str,
    image_id: str,
    threshold: int = VESSEL_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """读取一张 Vistel 血管图，返回 (灰度版, 二值版)。

    会核对血管图尺寸与同名彩照完全一致；不一致直接报错，不做静默缩放。
    """
    photo_path = layout.vistel_image(source_split, image_id)
    vessel_path = layout.vistel_vessel(source_split, image_id)
    width, height = image_size(photo_path)
    gray = read_gray(vessel_path)
    if gray.shape != (height, width):
        raise ValueError(
            f"血管图 {image_id} 尺寸 {gray.shape} 与彩照尺寸 {(height, width)} 不一致"
        )
    binary = binarize_vessel_map(gray, threshold=threshold)
    return gray, binary


def get_vessel_maps(
    layout: DatasetLayout,
    dataset: str,
    source_split: str,
    image_id: str,
    threshold: int = VESSEL_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray] | None:
    """统一入口：Vistel 返回 (灰度版, 二值版)，FIRE 返回 None。"""
    if dataset == "FIRE":
        return None
    if dataset == "Vistel":
        return load_vistel_vessel(layout, source_split, image_id, threshold=threshold)
    raise ValueError(f"未知数据集 {dataset!r}，应为 'FIRE' 或 'Vistel'")


def resize_vessel_maps(
    gray: np.ndarray,
    binary: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """把血管图灰度版和二值版一起缩放到 (width, height)。

    直接复用 fov.resize_image_and_mask：灰度版按图像规则插值（缩小用面积、
    其余用线性），二值版按最近邻并重新二值化，保证与同尺寸彩照对齐。
    """
    gray_arr = np.asarray(gray)
    binary_arr = np.asarray(binary)
    if gray_arr.ndim != 2 or binary_arr.ndim != 2:
        raise ValueError(
            f"血管图必须是二维数组，实际形状 {gray_arr.shape} / {binary_arr.shape}"
        )
    if gray_arr.shape != binary_arr.shape:
        raise ValueError(
            f"血管图灰度版形状 {gray_arr.shape} 与二值版形状 {binary_arr.shape} 不一致"
        )
    return fov.resize_image_and_mask(gray_arr, binary_arr, width, height)


def transform_vistel_with_vessel(
    image: np.ndarray,
    fov_mask: np.ndarray,
    vessel_gray: np.ndarray,
    bbox: fov.BBox,
    margin: int,
    width: int,
    height: int,
    threshold: int = VESSEL_THRESHOLD,
) -> dict[str, object]:
    """按同一个夹紧裁剪框和同一输出尺寸同步变换彩照、视野掩码和血管图。

    彩照与视野掩码用 fov.crop_image_and_mask 裁剪，血管图用返回的同一 box
    经 fov.crop_array 裁剪；缩放走 fov 的同步缩放规则。返回字典包含：
    image、fov_mask、vessel_gray、vessel_mask 和 crop_box（夹紧后的裁剪框，
    需写入输出元数据）。不在此函数内做视野外置零，调用方按需使用
    fov.zero_outside_fov。
    """
    img = np.asarray(image)
    mask = np.asarray(fov_mask)
    vessel = np.asarray(vessel_gray)
    if vessel.ndim != 2 or tuple(img.shape[:2]) != tuple(vessel.shape):
        raise ValueError(
            f"血管图形状 {vessel.shape} 与彩照形状 {img.shape[:2]} 不一致"
        )
    cropped_image, cropped_mask, box = fov.crop_image_and_mask(img, mask, bbox, margin)
    cropped_vessel_gray = fov.crop_array(vessel, box)
    cropped_vessel_binary = binarize_vessel_map(cropped_vessel_gray, threshold=threshold)

    resized_image, resized_mask = fov.resize_image_and_mask(
        cropped_image, cropped_mask, width, height
    )
    resized_vessel_gray, resized_vessel_binary = resize_vessel_maps(
        cropped_vessel_gray, cropped_vessel_binary, width, height
    )
    return {
        "image": resized_image,
        "fov_mask": resized_mask,
        "vessel_gray": resized_vessel_gray,
        "vessel_mask": resized_vessel_binary,
        "crop_box": box,
    }
