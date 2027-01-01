"""测试共用的合成数据、常量与脚本加载工具。

所有测试只依赖这里现场生成的小图，不读取真实 FIRE/Vistel 数据集。
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent

FIRE_SIZE = 64
VISTEL_SIZE = 64

FIRE_REFERENCE_IMAGES = ("A01_1", "A02_1", "A03_1")
FIRE_TEST_IMAGES = ("A01_2", "A02_2")
FIRE_GROUPS = ("A01", "A02", "A03")
FIRE_CONTROL_POINT_FILES = tuple(f"control_points_{group}_1_2.txt" for group in FIRE_GROUPS)

VISTEL_REFERENCE_IMAGES = (
    "vistel001_left_1",
    "vistel001_left_2",
    "vistel002_right_1",
)
VISTEL_TEST_IMAGES = ("vistel001_left_0", "vistel002_right_0")
VISTEL_GROUPS = ("vistel001_left", "vistel002_right")
VISTEL_ALL_IMAGES = VISTEL_REFERENCE_IMAGES + VISTEL_TEST_IMAGES

EXPECTED_AUDIT_SOURCE_COUNTS = {
    "FIRE": {"reference": len(FIRE_REFERENCE_IMAGES), "test": len(FIRE_TEST_IMAGES)},
    "Vistel": {"reference": len(VISTEL_REFERENCE_IMAGES), "test": len(VISTEL_TEST_IMAGES)},
}
EXPECTED_AUDIT_CONTROL_POINTS = len(FIRE_GROUPS)
EXPECTED_AUDIT_ODFOVEA_KEYS = len(VISTEL_ALL_IMAGES)
EXPECTED_AUDIT_STANDARD_SIZES = {"FIRE": (FIRE_SIZE, FIRE_SIZE), "Vistel": (VISTEL_SIZE, VISTEL_SIZE)}


def _ellipse_bounds(width: int, height: int) -> tuple[int, int, int, int]:
    margin = max(2, int(round(min(width, height) * 0.07)))
    return margin, margin, width - margin - 1, height - margin - 1


def fundus_image(width: int = FIRE_SIZE, height: int = FIRE_SIZE) -> np.ndarray:
    """生成一张有圆形视野、纹理和血管样线条的合成眼底彩照。"""
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    left, top, right, bottom = _ellipse_bounds(width, height)
    draw.ellipse((left, top, right, bottom), fill=(150, 80, 60))
    draw.ellipse(
        (
            int(width * 0.58),
            int(height * 0.36),
            int(width * 0.76),
            int(height * 0.54),
        ),
        fill=(220, 170, 120),
    )

    center_x, center_y = (width - 1) / 2.0, (height - 1) / 2.0
    radius_x, radius_y = (right - left) / 2.0, (bottom - top) / 2.0
    line_width = max(1, min(width, height) // 32)
    for angle_deg in (-70, -35, 0, 35, 70, 110, 145):
        theta = math.radians(angle_deg)
        start = (
            center_x + 0.20 * radius_x * math.cos(theta),
            center_y + 0.20 * radius_y * math.sin(theta),
        )
        end = (
            center_x + 0.88 * radius_x * math.cos(theta),
            center_y + 0.88 * radius_y * math.sin(theta),
        )
        draw.line([start, end], fill=(35, 185, 85), width=line_width)
    return np.asarray(canvas, dtype=np.uint8).copy()


def vessel_image(width: int = VISTEL_SIZE, height: int = VISTEL_SIZE) -> np.ndarray:
    """生成与 fundus_image 同视野范围的 Vistel 风格血管灰度图。"""
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    left, top, right, bottom = _ellipse_bounds(width, height)
    center_x, center_y = (width - 1) / 2.0, (height - 1) / 2.0
    radius_x, radius_y = (right - left) / 2.0, (bottom - top) / 2.0
    for angle_deg in (-65, -25, 15, 55, 95, 135):
        theta = math.radians(angle_deg)
        start = (
            center_x + 0.15 * radius_x * math.cos(theta),
            center_y + 0.15 * radius_y * math.sin(theta),
        )
        end = (
            center_x + 0.90 * radius_x * math.cos(theta),
            center_y + 0.90 * radius_y * math.sin(theta),
        )
        draw.line([start, end], fill=220, width=2)
    return np.asarray(canvas, dtype=np.uint8).copy()


def fov_mask_image(width: int = FIRE_SIZE, height: int = FIRE_SIZE) -> np.ndarray:
    """生成与合成眼底图同一椭圆范围的二值 FOV 掩码。"""
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    draw.ellipse(_ellipse_bounds(width, height), fill=255)
    return np.asarray(canvas, dtype=np.uint8).copy()


def save_array(path: Path, array: np.ndarray) -> None:
    """将 uint8 数组按后缀保存为 PNG/JPG，自动创建父目录。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(array)
    if target.suffix.lower() in {".jpg", ".jpeg"}:
        image.save(target, format="JPEG", quality=95)
    else:
        image.save(target)


def create_synthetic_dataset(root: Path) -> Path:
    """按 README 约定生成一份可被 manifest/audit/预处理脚本读取的小数据集。"""
    dataset_root = Path(root)
    for directory in (
        dataset_root / "FIRE" / "reference",
        dataset_root / "FIRE" / "test",
        dataset_root / "Vistel" / "reference",
        dataset_root / "Vistel" / "test",
        dataset_root / "Vistel" / "reference_vessel",
        dataset_root / "Vistel" / "test_vessel",
        dataset_root / "origin_dataset" / "FIRE" / "Masks",
        dataset_root / "origin_dataset" / "FIRE" / "Ground Truth",
        dataset_root / "origin_dataset" / "vistel_staff_fundus",
    ):
        directory.mkdir(parents=True, exist_ok=True)

    fire_image = fundus_image(FIRE_SIZE, FIRE_SIZE)
    for name in FIRE_REFERENCE_IMAGES:
        save_array(dataset_root / "FIRE" / "reference" / f"{name}.jpg", fire_image)
    for name in FIRE_TEST_IMAGES:
        save_array(dataset_root / "FIRE" / "test" / f"{name}.jpg", fire_image)
    save_array(dataset_root / "origin_dataset" / "FIRE" / "Masks" / "mask.png", fov_mask_image(FIRE_SIZE, FIRE_SIZE))
    for group in FIRE_GROUPS:
        (dataset_root / "origin_dataset" / "FIRE" / "Ground Truth" / f"control_points_{group}_1_2.txt").write_text(
            "synthetic control points\n", encoding="utf-8"
        )

    vistel_photo = fundus_image(VISTEL_SIZE, VISTEL_SIZE)
    vistel_vessels = vessel_image(VISTEL_SIZE, VISTEL_SIZE)
    odfovea: dict[str, dict[str, object]] = {}
    for source_split, names in (
        ("reference", VISTEL_REFERENCE_IMAGES),
        ("test", VISTEL_TEST_IMAGES),
    ):
        vessel_dir = "reference_vessel" if source_split == "reference" else "test_vessel"
        for name in names:
            save_array(dataset_root / "Vistel" / source_split / f"{name}.jpg", vistel_photo)
            save_array(dataset_root / "Vistel" / vessel_dir / f"{name}.png", vistel_vessels)
            odfovea[f"{name}.jpg"] = {
                "optic": {"x0": 0.55, "y0": 0.35, "x1": 0.72, "y1": 0.52},
                "fovea": {"x": 0.42, "y": 0.55},
            }

    (dataset_root / "origin_dataset" / "vistel_staff_fundus" / "odfovea.json").write_text(
        json.dumps(odfovea, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return dataset_root


def patch_audit_constants(monkeypatch, audit_module: ModuleType) -> None:
    """把小数据集的实际规模替换进 audit.py 当前写死的真实数据规模常量。"""
    monkeypatch.setattr(audit_module, "EXPECTED_SOURCE_COUNTS", copy.deepcopy(EXPECTED_AUDIT_SOURCE_COUNTS))
    monkeypatch.setattr(audit_module, "EXPECTED_CONTROL_POINTS", EXPECTED_AUDIT_CONTROL_POINTS)
    monkeypatch.setattr(audit_module, "EXPECTED_ODFOVEA_KEYS", EXPECTED_AUDIT_ODFOVEA_KEYS)
    monkeypatch.setattr(audit_module, "STANDARD_SIZES", copy.deepcopy(EXPECTED_AUDIT_STANDARD_SIZES))


_SCRIPT_CACHE: dict[Path, ModuleType] = {}


def load_script(relative_path: str) -> ModuleType:
    """按路径加载文件名以数字开头的预处理脚本。"""
    path = (REPO_ROOT / relative_path).resolve()
    cached = _SCRIPT_CACHE.get(path)
    if cached is not None:
        return cached
    module_name = "tested_script_" + re.sub(r"\W+", "_", path.stem)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load script: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    _SCRIPT_CACHE[path] = module
    return module
