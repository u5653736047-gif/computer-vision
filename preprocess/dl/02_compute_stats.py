"""深度学习管线：训练集归一化统计量计算脚本。

读取 dataset/processed/dl/cache/size<训练尺寸>/<dataset>/<image_id>.npz，
只使用清单中 split == "train" 的样本（可用 --dataset 进一步过滤），在确定性
缓存（不含随机增强）上、且只在 fov_mask > 0 的像素内统计：
  image        每通道（R、G、B）均值与标准差
  green_clahe  单通道均值与标准差
统计在 [0, 1] 尺度上进行（像素值先除以 255），总体标准差（ddof=0）。
结果写入缓存目录下的 stats.json；若使用 --dataset 过滤则写入 stats_<dataset>.json，
避免覆盖全量统计；val/test 与推理复用同一份 stats。
缓存图像视野外已置 0，这里严格按掩码筛选，避免黑角把均值方差拉偏。
本脚本不修改缓存，也不做数据增强。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocess.common.manifest import load_manifest
from preprocess.common.meta import write_json
from preprocess.common.paths import DatasetLayout, DatasetLayoutError

REQUIRED_KEYS = ("image", "green_clahe", "fov_mask")


def compute_stats(layout: DatasetLayout, image_size: int, dataset: str = "all") -> dict[str, object]:
    """根据训练集缓存计算归一化统计量并返回 stats 字典。"""
    if int(image_size) <= 0:
        raise ValueError(f"image_size 必须为正整数，实际为 {image_size}")
    rows = [
        row
        for row in load_manifest(layout)
        if row["split"] == "train" and (dataset == "all" or row["dataset"] == dataset)
    ]
    if not rows:
        raise ValueError(f"没有符合条件的训练集样本：dataset={dataset!r}")

    cache_dir = layout.dl_cache_dir(int(image_size))
    if not cache_dir.is_dir():
        raise FileNotFoundError(
            f"缓存目录不存在：{cache_dir}；请先运行 preprocess/dl/01_build_cache.py --image-size {int(image_size)}"
        )

    paths: list[Path] = []
    missing: list[str] = []
    for row in rows:
        npz_path = cache_dir / str(row["dataset"]) / f"{row['image_id']}.npz"
        if not npz_path.is_file():
            missing.append(f"{row['dataset']}/{row['image_id']}.npz")
        else:
            paths.append(npz_path)
    if missing:
        raise FileNotFoundError(
            f"缺少 {len(missing)} 个缓存文件（例如 {missing[:5]}），请先重新生成缓存"
        )

    image_sum = np.zeros(3, dtype=np.float64)
    image_sq_sum = np.zeros(3, dtype=np.float64)
    green_sum = 0.0
    green_sq_sum = 0.0
    pixel_count = 0
    image_count = 0

    for npz_path in paths:
        with np.load(npz_path, allow_pickle=False) as data:
            missing_keys = [key for key in REQUIRED_KEYS if key not in data.files]
            if missing_keys:
                raise ValueError(f"缓存 {npz_path} 缺少键 {missing_keys}")
            image = np.asarray(data["image"])
            green = np.asarray(data["green_clahe"])
            mask = np.asarray(data["fov_mask"])
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError(f"缓存 {npz_path} 的 image 必须是 uint8 (H, W, 3)，实际 {image.shape}/{image.dtype}")
        height, width = image.shape[:2]
        if green.shape != (height, width) or green.dtype != np.uint8:
            raise ValueError(f"缓存 {npz_path} 的 green_clahe 必须是 uint8 ({height}, {width})，实际 {green.shape}/{green.dtype}")
        if mask.shape != (height, width):
            raise ValueError(f"缓存 {npz_path} 的 fov_mask 形状 {mask.shape} 与 image 不一致")
        inside = mask > 0
        if not inside.any():
            raise ValueError(f"缓存 {npz_path} 的 fov_mask 没有前景像素")

        pixels = image[inside].astype(np.float64) / 255.0
        image_sum += pixels.sum(axis=0)
        image_sq_sum += (pixels * pixels).sum(axis=0)
        green_pixels = green[inside].astype(np.float64) / 255.0
        green_sum += float(green_pixels.sum())
        green_sq_sum += float((green_pixels * green_pixels).sum())
        pixel_count += int(inside.sum())
        image_count += 1

    image_mean = image_sum / pixel_count
    image_var = np.maximum(image_sq_sum / pixel_count - image_mean * image_mean, 0.0)
    image_std = np.sqrt(image_var)
    green_mean = green_sum / pixel_count
    green_var = max(green_sq_sum / pixel_count - green_mean * green_mean, 0.0)
    green_std = float(np.sqrt(green_var))

    return {
        "split": "train",
        "dataset": dataset,
        "image_size": int(image_size),
        "ddof": 0,
        "scale": "[0, 1]（像素值先除以 255 再统计）",
        "source": "确定性离线缓存（未做随机增强）；只在 fov_mask > 0 的像素上统计",
        "counts": {"images": image_count, "pixels": pixel_count},
        "image": {
            "channel_order": "R,G,B",
            "mean": [float(v) for v in image_mean],
            "std": [float(v) for v in image_std],
        },
        "green_clahe": {"mean": float(green_mean), "std": float(green_std)},
        "notes": {
            "normalization": "输出 tensor 时直接按 (x/255 - mean) / std 标准化；mean/std 已按 [0,1] 尺度给出",
            "reuse": "val/test 与推理必须复用同一份 stats.json",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="仅用训练集缓存计算每通道均值/方差并写入 stats.json")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--image-size", type=int, required=True, help="缓存对应的训练尺寸（必填）")
    parser.add_argument("--dataset", choices=("all", "FIRE", "Vistel"), default="all")
    args = parser.parse_args(argv)

    if args.image_size <= 0:
        print("参数非法：image-size 必须为正")
        return 1

    layout = DatasetLayout.from_env(args.dataset_root)
    try:
        layout.validate()
    except DatasetLayoutError as exc:
        print(exc)
        return 1

    try:
        report = compute_stats(layout, args.image_size, dataset=args.dataset)
    except (FileNotFoundError, ValueError) as exc:
        print(exc)
        return 1

    stats_name = "stats.json" if args.dataset == "all" else f"stats_{args.dataset}.json"
    stats_path = layout.dl_cache_dir(args.image_size) / stats_name
    write_json(stats_path, report)
    print(f"stats    : {stats_path}")
    print(f"images   : {report['counts']['images']}  pixels: {report['counts']['pixels']}")
    print(f"image    : mean={[round(v, 4) for v in report['image']['mean']]} std={[round(v, 4) for v in report['image']['std']]}")
    print(f"green_clahe: mean={report['green_clahe']['mean']:.4f} std={report['green_clahe']['std']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
