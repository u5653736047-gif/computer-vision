"""眼底数据集的图像读写辅助函数。

这里用 Pillow 而不是 cv2.imread / cv2.imwrite：仓库路径包含非 ASCII 字符
（大作业），且当前默认 Python 环境没有安装 OpenCV。所有读取函数都返回
uint8 numpy 数组：彩图为 RGB (H, W, 3)，单通道图为灰度 (H, W)。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


class ImageIOError(RuntimeError):
    """图像无法打开、解码或写入时抛出。"""


def image_size(path: str | Path) -> tuple[int, int]:
    """只读取图像文件头，返回 (width, height)。"""
    p = Path(path)
    try:
        with Image.open(p) as image:
            return int(image.width), int(image.height)
    except OSError as exc:
        raise ImageIOError(f"cannot read image header: {p}") from exc


def read_rgb(path: str | Path) -> np.ndarray:
    """把图像读取为形状 (H, W, 3) 的 RGB uint8 数组。"""
    p = Path(path)
    try:
        with Image.open(p) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    except OSError as exc:
        raise ImageIOError(f"cannot read RGB image: {p}") from exc


def read_gray(path: str | Path) -> np.ndarray:
    """把图像读取为形状 (H, W) 的单通道 uint8 数组。"""
    p = Path(path)
    try:
        with Image.open(p) as image:
            return np.asarray(image.convert("L"), dtype=np.uint8).copy()
    except OSError as exc:
        raise ImageIOError(f"cannot read grayscale image: {p}") from exc


def write_image(path: str | Path, array: np.ndarray) -> None:
    """写出 uint8 灰度 (H, W) 或 RGB (H, W, 3) 数组，格式由文件后缀决定。"""
    p = Path(path)
    if not p.suffix:
        raise ValueError(f"output path needs a file suffix: {p}")
    arr = np.asarray(array)
    if arr.dtype != np.uint8:
        raise TypeError(f"image array must be uint8, got {arr.dtype}")
    if arr.ndim == 2:
        image = Image.fromarray(arr)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        image = Image.fromarray(arr)
    else:
        raise ValueError(f"expected (H, W) or (H, W, 3) uint8 array, got shape {arr.shape}")
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        image.save(p)
    except (OSError, ValueError) as exc:
        raise ImageIOError(f"cannot write image: {p}") from exc
