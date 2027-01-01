"""关键点描述子提取：M1 原始 SIFT 与 M2 血管骨架关键点。

两种方法都读取预处理后的 CLAHE 增强图与视野掩码，描述子统一转为 RootSIFT。
- M1：在增强图上直接检测 SIFT 关键点（nfeatures=1200, contrastThreshold=0.02）。
- M2：先得到血管二值图（Vistel 用官方分割图对齐到预处理几何；FIRE 用
  Frangi 血管ness 取视野内响应最高的 10%），骨架化后取分叉/交叉点作为
  关键点，用梯度方向直方图确定主方向，再在原位置计算 SIFT 描述子。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import frangi
from skimage.morphology import skeletonize

from preprocess.common.manifest import load_manifest
from preprocess.common.meta import prepare_output_dir
from preprocess.common.paths import DatasetLayout

from .data import DEFAULT_VARIANT, load_processed_sample

REFERENCE_SIZE = 1024.0


@dataclass(frozen=True)
class DescriptorConfig:
    """关键点描述子提取参数。"""

    method: str = "m1"
    variant: str = DEFAULT_VARIANT
    nfeatures: int = 1200
    contrast: float = 0.02
    desc_size: float = 28.0
    include_endpoints: bool = False
    fire_percentile: float = 90.0
    fire_scale: int = 512

    def __post_init__(self) -> None:
        if self.method not in ("m1", "m2"):
            raise ValueError(f"method must be 'm1' or 'm2', got {self.method!r}")
        if int(self.nfeatures) <= 0:
            raise ValueError(f"nfeatures must be positive, got {self.nfeatures!r}")
        if not 0.0 < float(self.contrast) < 1.0:
            raise ValueError(f"contrast must be in (0, 1), got {self.contrast!r}")
        if float(self.desc_size) <= 0.0:
            raise ValueError(f"desc_size must be positive, got {self.desc_size!r}")
        if not 0.0 < float(self.fire_percentile) <= 100.0:
            raise ValueError(f"fire_percentile must be in (0, 100], got {self.fire_percentile!r}")
        if int(self.fire_scale) <= 0:
            raise ValueError(f"fire_scale must be positive, got {self.fire_scale!r}")

    def to_params(self) -> dict[str, object]:
        return {
            "method": str(self.method),
            "variant": str(self.variant),
            "nfeatures": int(self.nfeatures),
            "contrast": float(self.contrast),
            "desc_size": float(self.desc_size),
            "include_endpoints": bool(self.include_endpoints),
            "fire_percentile": float(self.fire_percentile),
            "fire_scale": int(self.fire_scale),
        }


@dataclass(frozen=True)
class DescriptorRecord:
    """一张图的关键点与 RootSIFT 描述子。"""

    pts: np.ndarray  # (N, 4): x, y, size, angle
    desc: np.ndarray  # (N, 128) L2 归一化 RootSIFT
    n_junction: int | None = None


def rootsift(desc: np.ndarray | None) -> np.ndarray:
    """L1 归一化 -> 开方 -> L2 归一化的 RootSIFT；空输入返回 (0, 128)。"""
    if desc is None or len(desc) == 0:
        return np.zeros((0, 128), np.float32)
    d = desc.astype(np.float32)
    d /= np.abs(d).sum(axis=1, keepdims=True) + 1e-7
    d = np.sqrt(d)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-7
    return d.astype(np.float32)


def extract_sift_descriptors(
    image: np.ndarray, mask: np.ndarray, config: DescriptorConfig
) -> tuple[np.ndarray, np.ndarray]:
    """M1：增强图上的 SIFT 关键点 + RootSIFT。"""
    sift = cv2.SIFT_create(
        nfeatures=int(config.nfeatures),
        contrastThreshold=float(config.contrast),
        edgeThreshold=10,
        sigma=1.6,
    )
    kps, desc = sift.detectAndCompute(image, mask)
    if desc is None or len(kps) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0, 128), np.float32)
    pts = np.array(
        [[k.pt[0], k.pt[1], k.size, k.angle] for k in kps], np.float32
    ).reshape(-1, 4)
    d = rootsift(desc)
    if len(pts) > config.nfeatures:
        response = np.array([k.response for k in kps], np.float32)
        order = np.argsort(-response)[: config.nfeatures]
        pts, d = pts[order], d[order]
    return pts, d.astype(np.float32)


def _fire_vessel_binary(
    image: np.ndarray,
    mask: np.ndarray,
    fire_percentile: float,
    fire_scale: int,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """FIRE 无血管标注：在降采样增强图上做 Frangi 血管ness 并取百分位阈值。"""
    height, width = image.shape
    scale = min(1.0, float(fire_scale) / float(max(height, width)))
    if scale < 1.0:
        small_w = max(1, int(round(width * scale)))
        small_h = max(1, int(round(height * scale)))
        small_image = cv2.resize(image, (small_w, small_h), interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(mask, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
    else:
        small_w, small_h = width, height
        small_image, small_mask = image, mask

    img = small_image.astype(np.float32) / 255.0
    resp = frangi(img, sigmas=(1.0, 1.5, 2.0, 2.5), black_ridges=True, cval=0.0)
    resp[small_mask == 0] = 0
    values = resp[small_mask > 0]
    threshold = float(np.percentile(values, fire_percentile)) if values.size else 1e-6
    binary = resp > max(threshold, 1e-6)
    min_size = max(8, int(25 * (small_image.shape[0] / REFERENCE_SIZE) ** 2))
    labels, nlab = ndi.label(binary, structure=ndi.generate_binary_structure(2, 1))
    if nlab > 0:
        sizes = np.bincount(labels.ravel())
        keep = sizes >= min_size
        keep[0] = False
        binary = keep[labels]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(
        binary.astype(np.uint8) * 255, cv2.MORPH_CLOSE, kernel
    ) > 0
    return binary, small_mask, (small_w, small_h)


def skeleton_keypoints(
    vessel_binary: np.ndarray,
    mask: np.ndarray,
    *,
    include_endpoints: bool = False,
    border: int = 12,
    merge_distance: float = 4.5,
) -> tuple[np.ndarray, np.ndarray]:
    """血管骨架分叉点（度 >= 3），可选端点（度 == 1）；返回点集与骨架。"""
    vb = np.asarray(vessel_binary) > 0
    height, width = vb.shape
    size = max(height, width)
    scaled_border = max(3, int(round(border * size / REFERENCE_SIZE)))
    skel = skeletonize(vb)
    skel_u8 = skel.astype(np.uint8)
    neighbours = ndi.convolve(
        skel_u8, np.ones((3, 3), np.uint8), mode="constant"
    ) - skel_u8
    branch = skel & (neighbours >= 3)
    labels, nlab = ndi.label(branch, structure=np.ones((3, 3), np.uint8))
    xs: list[float] = []
    ys: list[float] = []
    if nlab > 0:
        centers = ndi.center_of_mass(branch, labels, index=np.arange(1, nlab + 1))
        for y, x in np.atleast_2d(np.asarray(centers, dtype=float)):
            xi, yi = int(round(float(x))), int(round(float(y)))
            if (
                scaled_border <= xi < width - scaled_border
                and scaled_border <= yi < height - scaled_border
                and mask[yi, xi] > 0
            ):
                xs.append(float(x))
                ys.append(float(y))
    if include_endpoints:
        endpoints = skel & (neighbours == 1)
        ey, ex = np.nonzero(endpoints)
        for y, x in zip(ey, ex):
            if (
                scaled_border <= x < width - scaled_border
                and scaled_border <= y < height - scaled_border
                and mask[y, x] > 0
            ):
                xs.append(float(x))
                ys.append(float(y))

    pts = np.array(list(zip(xs, ys)), np.float32).reshape(-1, 2)
    if len(pts) > 1:
        keep: list[np.ndarray] = []
        used = np.zeros(len(pts), bool)
        for i in range(len(pts)):
            if used[i]:
                continue
            distances = np.linalg.norm(pts - pts[i], axis=1)
            group = np.where((distances <= merge_distance) & (~used))[0]
            used[group] = True
            keep.append(pts[group].mean(axis=0))
        pts = np.array(keep, np.float32).reshape(-1, 2)
    return pts, skel


def orientation_hist(
    gx: np.ndarray, gy: np.ndarray, x: float, y: float, radius: int
) -> float:
    """patch 内梯度主方向（36 bin 直方图，高斯加权）。"""
    xi, yi = int(round(x)), int(round(y))
    x0, x1 = max(xi - radius, 0), min(xi + radius + 1, gx.shape[1])
    y0, y1 = max(yi - radius, 0), min(yi + radius + 1, gx.shape[0])
    px, py = gx[y0:y1, x0:x1], gy[y0:y1, x0:x1]
    magnitude = np.hypot(px, py)
    angle = (np.degrees(np.arctan2(py, px)) + 360.0) % 360.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    weights = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * (radius * 0.5) ** 2))
    hist, _ = np.histogram(angle, bins=36, range=(0, 360), weights=magnitude * weights)
    hist = ndi.gaussian_filter1d(hist, 1.2, mode="wrap")
    peak = int(np.argmax(hist))
    return float((peak + 0.5) * 10.0)


def extract_vessel_descriptors(
    image: np.ndarray,
    mask: np.ndarray,
    vessel: np.ndarray | None,
    dataset: str,
    config: DescriptorConfig,
) -> tuple[np.ndarray, np.ndarray, int]:
    """M2：血管骨架分叉点 + SIFT 描述子，返回 (pts, desc, 分叉点数)。"""
    if dataset == "FIRE":
        small_binary, small_mask, (small_w, small_h) = _fire_vessel_binary(
            image, mask, config.fire_percentile, config.fire_scale
        )
        junctions, _ = skeleton_keypoints(
            small_binary,
            small_mask,
            include_endpoints=config.include_endpoints,
        )
        if junctions.size:
            junctions[:, 0] *= image.shape[1] / float(small_w)
            junctions[:, 1] *= image.shape[0] / float(small_h)
    elif dataset == "Vistel":
        if vessel is None:
            raise ValueError("Vistel vessel map is required for method 'm2'")
        if vessel.shape != image.shape:
            raise ValueError(f"vessel map shape {vessel.shape} != image shape {image.shape}")
        junctions, _ = skeleton_keypoints(
            vessel,
            mask,
            include_endpoints=config.include_endpoints,
        )
    else:
        raise ValueError(f"unknown dataset {dataset!r}; expected 'FIRE' or 'Vistel'")

    n_junction = int(len(junctions))
    if n_junction == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0, 128), np.float32), 0

    enhanced = image.astype(np.float32)
    gx = cv2.Sobel(enhanced, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(enhanced, cv2.CV_32F, 0, 1, ksize=3)
    keypoints = [
        cv2.KeyPoint(
            float(x),
            float(y),
            float(config.desc_size),
            float(orientation_hist(gx, gy, float(x), float(y), radius=16)),
        )
        for x, y in junctions
    ]
    sift = cv2.SIFT_create()
    keypoints, desc = sift.compute(image, keypoints)
    if desc is None or len(keypoints) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0, 128), np.float32), n_junction
    pts = np.array(
        [[k.pt[0], k.pt[1], k.size, k.angle] for k in keypoints], np.float32
    ).reshape(-1, 4)
    return pts, rootsift(desc).astype(np.float32), n_junction


def extract_descriptors_for_sample(
    layout: DatasetLayout,
    *,
    dataset: str,
    source_split: str,
    image_id: str,
    vessel_path: str | Path | None = None,
    config: DescriptorConfig | None = None,
) -> DescriptorRecord:
    """读取预处理样本并计算描述子（不写缓存）。"""
    cfg = config or DescriptorConfig()
    sample = load_processed_sample(
        layout,
        dataset,
        source_split,
        image_id,
        vessel_path=vessel_path,
        variant=cfg.variant,
    )
    if cfg.method == "m1":
        pts, desc = extract_sift_descriptors(sample.image, sample.mask, cfg)
        return DescriptorRecord(pts=pts, desc=desc, n_junction=None)
    pts, desc, n_junction = extract_vessel_descriptors(
        sample.image, sample.mask, sample.vessel, dataset, cfg
    )
    return DescriptorRecord(pts=pts, desc=desc, n_junction=n_junction)


def descriptors_dir(layout: DatasetLayout, dataset: str, config: DescriptorConfig) -> Path:
    """描述子缓存目录：processed/keypoint/descriptors/<dataset>_<method>/<variant>/。"""
    return (
        layout.processed_dir
        / "keypoint"
        / "descriptors"
        / f"{dataset}_{config.method}"
        / config.variant
    )


def ensure_descriptor_dir(
    layout: DatasetLayout, dataset: str, config: DescriptorConfig
) -> Path:
    """准备描述子目录并校验 params.json。"""
    directory = descriptors_dir(layout, dataset, config)
    return prepare_output_dir(directory, config.to_params())


def descriptor_path(
    layout: DatasetLayout, dataset: str, config: DescriptorConfig, image_id: str
) -> Path:
    return descriptors_dir(layout, dataset, config) / f"{image_id}.npz"


def save_descriptor(path: str | Path, record: DescriptorRecord) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        np.savez(
            handle,
            pts=np.asarray(record.pts, dtype=np.float32),
            desc=np.asarray(record.desc, dtype=np.float16),
        )
    return target


def load_descriptor(path: str | Path) -> DescriptorRecord:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"descriptor cache not found: {target}")
    with np.load(target) as data:
        pts = np.asarray(data["pts"], dtype=np.float32)
        desc = np.asarray(data["desc"], dtype=np.float32)
    return DescriptorRecord(pts=pts, desc=desc)


def extract_dataset_descriptors(
    layout: DatasetLayout,
    dataset: str,
    config: DescriptorConfig,
    *,
    source_split: str = "all",
    limit: int = 0,
    progress: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """为 manifest 中某数据集生成描述子缓存；已存在的缓存跳过。"""
    if limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")
    directory = ensure_descriptor_dir(layout, dataset, config)
    rows = [
        row
        for row in load_manifest(layout)
        if str(row["dataset"]) == dataset
        and (source_split == "all" or str(row["source_split"]) == source_split)
    ]
    if limit > 0:
        rows = rows[:limit]
    extracted = 0
    cached = 0
    for index, row in enumerate(rows):
        image_id = str(row["image_id"])
        path = directory / f"{image_id}.npz"
        if path.is_file():
            cached += 1
            continue
        vessel_rel = str(row.get("vessel_path") or "").strip()
        vessel_path = layout.abs(vessel_rel) if vessel_rel else None
        record = extract_descriptors_for_sample(
            layout,
            dataset=dataset,
            source_split=str(row["source_split"]),
            image_id=image_id,
            vessel_path=vessel_path,
            config=config,
        )
        save_descriptor(path, record)
        extracted += 1
        if progress is not None and ((index + 1) % 10 == 0 or index == len(rows) - 1):
            extra = f" junctions={record.n_junction}" if record.n_junction is not None else ""
            progress(
                f"[{dataset}/{config.method}] {index + 1}/{len(rows)} "
                f"kp={len(record.pts)}{extra}"
            )
    return {"total": len(rows), "extracted": extracted, "cached": cached}

