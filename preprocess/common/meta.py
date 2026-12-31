"""几何参数记录与输出文件写入规范。

预处理在每次裁剪/缩放后记录几何参数（原图尺寸、视野外接框、夹紧裁剪框、
输出尺寸、缩放比例、操作顺序），供算法组自行做标注坐标换算；这里不做坐标
换算，也不解析标注文件。

同时提供两条管线共用的输出写入工具：
- prepare_output_dir：校验/写入目录下的 params.json，参数不一致时报错不覆盖；
- write_json / write_png / write_npy：按约定写出 JSON、PNG 和 NPY；
- build_geometry_meta：生成统一格式的几何参数 meta 字典。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocess.common.io_fundus import write_image

BBox = tuple[int, int, int, int]


def fmt_number(value: float) -> str:
    """把参数格式化为适合放进 variant 名称的短字符串（去掉多余的 0）。"""
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.6f}".rstrip("0").rstrip(".")


def write_json(path: str | Path, data: Any) -> None:
    """按固定格式（UTF-8、排序键、缩进 2、末尾换行）写 JSON，保证可复现。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    target.write_text(text, encoding="utf-8")


def dumps_compact(data: Any) -> str:
    """把 meta 等字典序列化为紧凑 JSON 字符串（用于嵌入 npz）。"""
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_png(path: str | Path, array: np.ndarray) -> None:
    """写出 uint8 灰度 (H, W) 或 RGB (H, W, 3) PNG。"""
    arr = np.asarray(array)
    if arr.dtype != np.uint8:
        raise TypeError(f"PNG 输出要求 uint8 数组，实际为 {arr.dtype}")
    if arr.ndim == 2:
        pass
    elif arr.ndim == 3 and arr.shape[2] == 3:
        pass
    else:
        raise ValueError(f"PNG 输出要求 (H, W) 或 (H, W, 3)，实际形状 {arr.shape}")
    write_image(path, arr)


def write_npy(path: str | Path, array: np.ndarray) -> None:
    """写出 .npy 数组（不自动追加后缀，不允许 pickle）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        np.save(handle, np.asarray(array), allow_pickle=False)


def prepare_output_dir(directory: str | Path, params: Mapping[str, Any]) -> Path:
    """准备输出目录并写入/校验 params.json。

    目录不存在时创建并写入 params.json；目录已存在时比较已有 params.json，
    一致则继续使用，不一致直接报错（不允许同名 variant 用不同参数覆盖）。
    """
    target = Path(directory)
    params_path = target / "params.json"
    params_dict = json.loads(json.dumps(dict(params), ensure_ascii=False))
    if params_path.is_file():
        existing = json.loads(params_path.read_text(encoding="utf-8"))
        if existing != params_dict:
            raise ValueError(
                f"输出目录已存在且 params.json 与本次参数不一致，"
                f"请更换 variant 名称/参数或删除旧目录：{target}"
            )
        return target
    target.mkdir(parents=True, exist_ok=True)
    write_json(params_path, params_dict)
    return target


def build_geometry_meta(
    *,
    dataset: str,
    image_id: str,
    source_split: str,
    split: str,
    original_width: int,
    original_height: int,
    fov_bbox: Sequence[int],
    crop_box: Sequence[int],
    output_width: int,
    output_height: int,
    operation_order: Sequence[str],
    landmarks_path: str = "",
    vessel_path: str = "",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """生成统一的几何参数 meta 字典。

    fov_bbox 与 crop_box 都是原图坐标下的半开区间 (x0, y0, x1, y1)；
    scale_x = output_width / crop_width，scale_y = output_height / crop_height。
    operation_order 记录裁剪、置零、缩放等操作顺序，算法组据此自行换算坐标。
    """
    if len(fov_bbox) != 4 or len(crop_box) != 4:
        raise ValueError("fov_bbox 与 crop_box 都必须是 4 个整数 (x0, y0, x1, y1)")
    x0, y0, x1, y1 = (int(v) for v in crop_box)
    if not (0 <= x0 < x1 <= int(original_width) and 0 <= y0 < y1 <= int(original_height)):
        raise ValueError(
            f"crop_box {tuple(crop_box)} 超出原图尺寸 {(original_height, original_width)}"
        )
    if int(output_width) <= 0 or int(output_height) <= 0:
        raise ValueError("输出尺寸必须为正整数")
    crop_width = x1 - x0
    crop_height = y1 - y0
    meta: dict[str, Any] = {
        "dataset": str(dataset),
        "image_id": str(image_id),
        "source_split": str(source_split),
        "split": str(split),
        "original_width": int(original_width),
        "original_height": int(original_height),
        "fov_bbox": [int(v) for v in fov_bbox],
        "crop_box": [x0, y0, x1, y1],
        "output_width": int(output_width),
        "output_height": int(output_height),
        "scale_x": float(output_width) / float(crop_width),
        "scale_y": float(output_height) / float(crop_height),
        "operation_order": [str(v) for v in operation_order],
        "landmarks_path": str(landmarks_path),
        "vessel_path": str(vessel_path),
    }
    if extra:
        for key, value in extra.items():
            if key in meta:
                raise ValueError(f"extra 字段与几何参数字段重名：{key}")
            meta[str(key)] = value
    return meta
