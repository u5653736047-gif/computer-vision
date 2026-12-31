"""FIRE 与 Vistel 眼底图像的视野（FOV）掩码。

FIRE 自带一张共享二值掩码 origin_dataset/FIRE/Masks/mask.png
（2912×2912，取值只有 {0, 255}，前景占比 68.56%）；所有 FIRE 图像都是
2912×2912，直接使用这张掩码。

Vistel 没有提供 FOV 掩码，因此对每张彩照单独生成：灰度 > 15 保留圆形视网膜，
用按 min(高, 宽) 定尺寸的椭圆核做形态学闭运算清理边界，再取最大外轮廓
并填充，得到单一连通域且内部孔洞全部填实。对全部 198 张 Vistel 彩照实测，
灰度 <= 15 的像素占比中位数为 22.45%（10%–90% 分位 22.38%–22.49%），
与黑色四角占比吻合，且在阈值 5 到 30 之间几乎不变。

全模块约定：掩码为 uint8、取值 {0, 255}；外接框为半开区间 (x0, y0, x1, y1)，
坐标属于其所在数组的像素坐标系。cv2 采用延迟导入，未安装 OpenCV 时
不涉及图像的几何辅助函数仍可使用。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocess.common.io_fundus import image_size, read_gray, read_rgb
from preprocess.common.paths import DatasetLayout

try:
    import cv2
except ImportError:  # pragma: no cover - 取决于运行环境
    cv2 = None

MASK_FOREGROUND = 255
MASK_BACKGROUND = 0
MASK_CUTOFF = 128
BBox = tuple[int, int, int, int]


@dataclass(frozen=True)
class FovConfig:
    """计算 Vistel FOV 掩码时使用的参数。"""

    vistel_threshold: int = 15
    close_kernel_ratio: float = 0.01
    min_close_kernel: int = 5

    def __post_init__(self) -> None:
        if not 0 <= int(self.vistel_threshold) < 255:
            raise ValueError(f"vistel_threshold must be in [0, 255), got {self.vistel_threshold}")
        if float(self.close_kernel_ratio) <= 0.0:
            raise ValueError(f"close_kernel_ratio must be positive, got {self.close_kernel_ratio}")
        if int(self.min_close_kernel) < 3:
            raise ValueError(f"min_close_kernel must be >= 3, got {self.min_close_kernel}")


DEFAULT_FOV_CONFIG = FovConfig()


def _require_cv2() -> None:
    if cv2 is None:
        raise ImportError(
            "OpenCV (cv2) is required for FOV mask generation / resizing; "
            "install opencv-python or repair the project virtual environment"
        )


def _as_binary_mask(mask: np.ndarray, name: str = "mask") -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got shape {array.shape}")
    binary = (array >= MASK_CUTOFF).astype(np.uint8) * MASK_FOREGROUND
    return binary


def mask_bbox(mask: np.ndarray) -> BBox:
    """返回 mask > 0 区域的半开外接框 (x0, y0, x1, y1)。"""
    binary = np.asarray(mask) > 0
    if binary.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {binary.shape}")
    rows = np.flatnonzero(binary.any(axis=1))
    cols = np.flatnonzero(binary.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        raise ValueError("FOV mask has no foreground pixels")
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def compute_crop_box(bbox: BBox, image_shape: tuple[int, ...], margin: int = 0) -> BBox:
    """把 bbox 按 margin 像素向外扩展并夹紧到图像范围内，返回夹紧后的框。"""
    if len(image_shape) < 2:
        raise ValueError("image_shape must contain height and width")
    height, width = int(image_shape[0]), int(image_shape[1])
    if int(margin) < 0:
        raise ValueError(f"margin must be non-negative, got {margin}")
    x0, y0, x1, y1 = (int(value) for value in bbox)
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"bbox {bbox} is outside image {(height, width)}")
    pad = int(margin)
    clamped = (
        max(0, x0 - pad),
        max(0, y0 - pad),
        min(width, x1 + pad),
        min(height, y1 + pad),
    )
    return clamped


def crop_array(array: np.ndarray, box: BBox) -> np.ndarray:
    """返回按半开框 (x0, y0, x1, y1) 裁剪后的数组副本。"""
    arr = np.asarray(array)
    if arr.ndim not in (2, 3):
        raise ValueError(f"expected a 2-D or 3-D array, got shape {arr.shape}")
    height, width = arr.shape[:2]
    x0, y0, x1, y1 = (int(value) for value in box)
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"crop box {box} is outside array shape {(height, width)}")
    return arr[y0:y1, x0:x1].copy()


def zero_outside_fov(image: np.ndarray, fov_mask: np.ndarray) -> np.ndarray:
    """返回图像副本，掩码外的像素全部置 0。"""
    img = np.asarray(image)
    if img.ndim not in (2, 3):
        raise ValueError(f"image must be 2-D or 3-D, got shape {img.shape}")
    mask = np.asarray(fov_mask)
    if mask.ndim != 2:
        raise ValueError(f"fov_mask must be 2-D, got shape {mask.shape}")
    if tuple(img.shape[:2]) != tuple(mask.shape):
        raise ValueError(
            f"image shape {img.shape[:2]} does not match fov_mask shape {mask.shape}"
        )
    result = img.copy()
    result[mask <= 0] = 0
    return result


def crop_image_and_mask(
    image: np.ndarray,
    fov_mask: np.ndarray,
    bbox: BBox,
    margin: int = 0,
) -> tuple[np.ndarray, np.ndarray, BBox]:
    """用同一个按边距扩展并夹紧后的框裁剪图像和 fov_mask。

    返回 (cropped_image, cropped_mask, clamped_box)；请把 clamped_box 记为
    输出元数据里的 crop_box，因为边距可能在图像边界处被截断。
    """
    img = np.asarray(image)
    mask = np.asarray(fov_mask)
    if tuple(img.shape[:2]) != tuple(mask.shape):
        raise ValueError(
            f"image shape {img.shape[:2]} does not match fov_mask shape {mask.shape}"
        )
    clamped = compute_crop_box(bbox, img.shape, margin=margin)
    return crop_array(img, clamped), crop_array(mask, clamped), clamped


def resize_image_and_mask(
    image: np.ndarray,
    fov_mask: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """把图像和 fov_mask 一起缩放到 (width, height)，保持两者对齐。

    图像缩小时用 INTER_AREA、其余情况用 INTER_LINEAR；掩码用
    INTER_NEAREST 并重新二值化为 {0, 255}。
    """
    _require_cv2()
    img = np.asarray(image)
    mask = np.asarray(fov_mask)
    if img.ndim not in (2, 3):
        raise ValueError(f"image must be 2-D or 3-D, got shape {img.shape}")
    if mask.ndim != 2 or tuple(img.shape[:2]) != tuple(mask.shape):
        raise ValueError(
            f"fov_mask shape {mask.shape} does not match image shape {img.shape[:2]}"
        )
    out_w, out_h = int(width), int(height)
    if out_w <= 0 or out_h <= 0:
        raise ValueError(f"output size must be positive, got {(out_w, out_h)}")
    in_h, in_w = img.shape[:2]
    shrinking = out_w <= in_w and out_h <= in_h
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    resized_image = cv2.resize(img, (out_w, out_h), interpolation=interpolation)
    resized_mask = cv2.resize(
        (mask > 0).astype(np.uint8) * MASK_FOREGROUND,
        (out_w, out_h),
        interpolation=cv2.INTER_NEAREST,
    )
    resized_mask = np.where(resized_mask >= MASK_CUTOFF, MASK_FOREGROUND, 0).astype(np.uint8)
    return resized_image, resized_mask


def fire_fov_mask(layout: DatasetLayout, image_path: str | Path | None = None) -> np.ndarray:
    """读取共享的 2912×2912 FIRE 掩码，统一为 uint8 {0, 255}。

    传入 image_path 时，其 (宽, 高) 必须与掩码完全一致；
    不一致直接报错，而不是悄悄缩放。
    """
    raw = read_gray(layout.fire_mask_path)
    mask = _as_binary_mask(raw, name="FIRE mask")
    if image_path is not None:
        width, height = image_size(image_path)
        if mask.shape != (height, width):
            raise ValueError(
                f"FIRE mask shape {mask.shape} does not match image "
                f"{Path(image_path).name} size {(height, width)}"
            )
    if not mask.any():
        raise ValueError(f"FIRE mask has no foreground pixels: {layout.fire_mask_path}")
    return mask


def _odd_kernel_size(value: float, minimum: int) -> int:
    size = max(int(minimum), int(round(float(value))))
    if size % 2 == 0:
        size += 1
    return size


def vistel_fov_mask(rgb: np.ndarray, config: FovConfig = DEFAULT_FOV_CONFIG) -> np.ndarray:
    """计算单张 Vistel RGB 图像的 FOV 掩码，返回 uint8 {0, 255}。"""
    _require_cv2()
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError(f"expected RGB image of shape (H, W, 3), got {image.shape}")
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    binary = np.where(gray > int(config.vistel_threshold), MASK_FOREGROUND, MASK_BACKGROUND).astype(
        np.uint8
    )
    kernel_size = _odd_kernel_size(min(height, width) * float(config.close_kernel_ratio), config.min_close_kernel)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Vistel FOV mask is empty: no contour found above the threshold")
    largest = max(contours, key=cv2.contourArea)
    filled = np.zeros_like(gray, dtype=np.uint8)
    cv2.drawContours(filled, [largest], -1, int(MASK_FOREGROUND), thickness=cv2.FILLED)
    mask = np.where(filled >= MASK_CUTOFF, MASK_FOREGROUND, MASK_BACKGROUND).astype(np.uint8)
    if not mask.any():
        raise ValueError("Vistel FOV mask is empty after contour filling")
    return mask


def get_fov_mask(
    layout: DatasetLayout,
    dataset: str,
    image_path: str | Path | None = None,
    config: FovConfig = DEFAULT_FOV_CONFIG,
) -> np.ndarray:
    """统一 FOV 掩码入口：FIRE 使用共享掩码，Vistel 按图计算。

    返回的掩码始终是图像原始分辨率；完成裁剪后需要与图像一起
    通过 resize_image_and_mask 缩放。
    """
    if dataset == "FIRE":
        return fire_fov_mask(layout, image_path)
    if dataset == "Vistel":
        if image_path is None:
            raise ValueError("Vistel FOV mask is per image: image_path is required")
        return vistel_fov_mask(read_rgb(image_path), config=config)
    raise ValueError(f"unknown dataset {dataset!r}; expected 'FIRE' or 'Vistel'")


def mask_summary(mask: np.ndarray) -> dict[str, object]:
    """给 params.json 用的简要溯源信息：外接框与前景占比。"""
    binary = np.asarray(mask) > 0
    if binary.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {binary.shape}")
    return {
        "bbox": list(mask_bbox(binary)),
        "foreground_ratio": float(binary.mean()),
    }
