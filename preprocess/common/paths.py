"""眼底预处理管线的数据集目录结构与路径解析。

数据集只存在于本地，不提交到版本库（.gitignore 忽略 /dataset/）。
路径从本文件所在位置推导，可用环境变量 FUNDUS_DATASET_ROOT 或
--dataset-root 覆盖，因此无论当前工作目录在哪、数据集文件夹搬到何处，
代码都能正常工作。
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = REPO_ROOT / "dataset"
DATASET_ROOT_ENV = "FUNDUS_DATASET_ROOT"

FIRE_SPLITS = ("reference", "test")
VISTEL_VESSEL_DIRS = {"reference": "reference_vessel", "test": "test_vessel"}

FIRE_MASK_REL = "origin_dataset/FIRE/Masks/mask.png"
FIRE_CONTROL_POINTS_DIR_REL = "origin_dataset/FIRE/Ground Truth"
ODFOVEA_REL = "origin_dataset/vistel_staff_fundus/odfovea.json"

# 只要求预处理流程真正会读取的输入；origin_dataset 的其余部分
#（原始 Images、ImageData_mask、ImageData_mask_vesselseg）可以不存在。
EXPECTED_INPUT_DIRS = (
    "FIRE/reference",
    "FIRE/test",
    "Vistel/reference",
    "Vistel/reference_vessel",
    "Vistel/test",
    "Vistel/test_vessel",
    FIRE_CONTROL_POINTS_DIR_REL,
)
EXPECTED_INPUT_FILES = (
    FIRE_MASK_REL,
    ODFOVEA_REL,
)


class DatasetLayoutError(RuntimeError):
    """本地数据集与预期目录结构不一致时抛出。"""


def resolve_dataset_root(override: str | os.PathLike[str] | None = None) -> Path:
    """解析数据集根目录：显式参数 > 环境变量 > 仓库根目录/dataset。"""
    if override is not None and str(override).strip():
        return Path(override).expanduser().resolve()
    env_value = os.environ.get(DATASET_ROOT_ENV, "").strip()
    if env_value:
        return Path(env_value).expanduser().resolve()
    return DEFAULT_DATASET_ROOT.resolve()


def fire_image_rel(split: str, image_id: str) -> str:
    """FIRE 划分图像相对数据集根目录的 POSIX 路径。"""
    if split not in FIRE_SPLITS:
        raise ValueError(f"FIRE split must be one of {FIRE_SPLITS}, got {split!r}")
    return f"FIRE/{split}/{image_id}.jpg"


def fire_control_points_rel(pair_id: str) -> str:
    """FIRE 某一图像对控制点文件相对数据集根目录的 POSIX 路径。"""
    return f"{FIRE_CONTROL_POINTS_DIR_REL}/control_points_{pair_id}_1_2.txt"


def vistel_image_rel(split: str, image_id: str) -> str:
    """Vistel 划分彩照相对数据集根目录的 POSIX 路径。"""
    if split not in VISTEL_VESSEL_DIRS:
        raise ValueError(f"Vistel split must be one of {tuple(VISTEL_VESSEL_DIRS)}, got {split!r}")
    return f"Vistel/{split}/{image_id}.jpg"


def vistel_vessel_rel(split: str, image_id: str) -> str:
    """Vistel 对应血管图相对数据集根目录的 POSIX 路径。"""
    if split not in VISTEL_VESSEL_DIRS:
        raise ValueError(f"Vistel split must be one of {tuple(VISTEL_VESSEL_DIRS)}, got {split!r}")
    return f"Vistel/{VISTEL_VESSEL_DIRS[split]}/{image_id}.png"


@dataclass(frozen=True)
class DatasetLayout:
    """预处理代码全部输入与输出路径的类型化访问入口。"""

    root: Path

    @classmethod
    def from_env(cls, override: str | os.PathLike[str] | None = None) -> "DatasetLayout":
        return cls(resolve_dataset_root(override))

    # ---- 只读输入 ---------------------------------------------------------
    def fire_image(self, split: str, image_id: str) -> Path:
        return self.root / fire_image_rel(split, image_id)

    def fire_control_points(self, pair_id: str) -> Path:
        return self.root / fire_control_points_rel(pair_id)

    def vistel_image(self, split: str, image_id: str) -> Path:
        return self.root / vistel_image_rel(split, image_id)

    def vistel_vessel(self, split: str, image_id: str) -> Path:
        return self.root / vistel_vessel_rel(split, image_id)

    @property
    def fire_mask_path(self) -> Path:
        return self.root / FIRE_MASK_REL

    @property
    def odfovea_path(self) -> Path:
        return self.root / ODFOVEA_REL

    @property
    def input_dirs(self) -> tuple[Path, ...]:
        return tuple(self.root / rel for rel in EXPECTED_INPUT_DIRS)

    @property
    def input_files(self) -> tuple[Path, ...]:
        return tuple(self.root / rel for rel in EXPECTED_INPUT_FILES)

    # ---- 生成产物（位于被 git 忽略的 dataset/processed 内）-----------------
    @property
    def processed_dir(self) -> Path:
        return self.root / "processed"

    @property
    def manifests_dir(self) -> Path:
        return self.processed_dir / "manifests"

    @property
    def manifest_csv_path(self) -> Path:
        return self.manifests_dir / "manifest.csv"

    @property
    def splits_json_path(self) -> Path:
        return self.manifests_dir / "splits.json"

    @property
    def audit_json_path(self) -> Path:
        return self.manifests_dir / "audit.json"

    @property
    def dl_dir(self) -> Path:
        return self.processed_dir / "dl"

    def dl_cache_dir(self, image_size: int) -> Path:
        """某个训练尺寸对应的缓存目录，例如 processed/dl/cache/size768。"""
        if int(image_size) <= 0:
            raise ValueError(f"image_size must be positive, got {image_size!r}")
        return self.dl_dir / "cache" / f"size{int(image_size)}"

    @property
    def traditional_dir(self) -> Path:
        return self.processed_dir / "traditional"

    def traditional_variant_dir(self, feature_class: str, variant: str) -> Path:
        if feature_class not in ("keypoint", "global"):
            raise ValueError(f"feature_class must be 'keypoint' or 'global', got {feature_class!r}")
        return self.traditional_dir / feature_class / variant

    # ---- 校验与辅助方法 ----------------------------------------------------
    def missing_inputs(self) -> list[str]:
        """返回缺失输入相对数据集根目录的路径列表（空列表表示结构完整）。"""
        missing: list[str] = []
        if not self.root.is_dir():
            missing.append(".")
            return missing
        for rel in EXPECTED_INPUT_DIRS:
            if not (self.root / rel).is_dir():
                missing.append(rel + "/")
        for rel in EXPECTED_INPUT_FILES:
            if not (self.root / rel).is_file():
                missing.append(rel)
        return missing

    def validate(self) -> None:
        """抛出一个清晰错误，列出数据集中所有缺失项。"""
        if not self.root.is_dir():
            raise DatasetLayoutError(self._missing_message(["."]))
        missing = self.missing_inputs()
        if missing:
            raise DatasetLayoutError(self._missing_message(missing))

    def _missing_message(self, missing: list[str]) -> str:
        lines = [
            f"Dataset layout is incomplete under: {self.root}",
            "The dataset is local only (ignored by git); place or point to it via "
            f"--dataset-root or {DATASET_ROOT_ENV}.",
            "Expected input tree:",
            "  dataset/",
            *[f"  ├─ {rel}" for rel in EXPECTED_INPUT_DIRS],
            *[f"  ├─ {rel}" for rel in EXPECTED_INPUT_FILES],
            "Missing:",
            *[f"  - {rel}" for rel in missing],
        ]
        return "\n".join(lines)

    def ensure_output_dirs(self) -> list[Path]:
        """创建 processed/ 输出目录骨架并返回创建出的目录。"""
        dirs = [self.processed_dir, self.manifests_dir, self.dl_dir / "cache", self.traditional_dir]
        for directory in dirs:
            directory.mkdir(parents=True, exist_ok=True)
        return dirs

    def rel(self, path: str | os.PathLike[str]) -> str:
        """把数据集根目录下的路径转换为相对数据集根目录的 POSIX 字符串。"""
        resolved = Path(path).resolve()
        relative = resolved.relative_to(self.root.resolve())
        return relative.as_posix()

    def abs(self, rel_path: str) -> Path:
        """把清单中的相对数据集根目录 POSIX 路径解析为绝对路径。"""
        return self.root / Path(*Path(rel_path).parts)


def _count_files(directory: Path, suffix: str | None = None) -> int:
    if not directory.is_dir():
        return 0
    entries = [p for p in directory.iterdir() if p.is_file()]
    if suffix is not None:
        entries = [p for p in entries if p.suffix.lower() == suffix]
    return len(entries)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check and report the local dataset layout.")
    parser.add_argument("--dataset-root", default=None, help=f"override dataset root (default: {DATASET_ROOT_ENV} or repo/dataset)")
    parser.add_argument("--create-output-dirs", action="store_true", help="create dataset/processed skeleton")
    args = parser.parse_args(argv)

    layout = DatasetLayout.from_env(args.dataset_root)
    print(f"REPO_ROOT    : {REPO_ROOT}")
    print(f"DATASET_ROOT : {layout.root}")
    missing = layout.missing_inputs()
    if missing:
        print(layout._missing_message(missing))
        return 1

    print("input counts :")
    print(f"  FIRE/reference          : {_count_files(layout.root / 'FIRE/reference', '.jpg')}")
    print(f"  FIRE/test               : {_count_files(layout.root / 'FIRE/test', '.jpg')}")
    print(f"  Vistel/reference        : {_count_files(layout.root / 'Vistel/reference', '.jpg')}")
    print(f"  Vistel/reference_vessel : {_count_files(layout.root / 'Vistel/reference_vessel', '.png')}")
    print(f"  Vistel/test             : {_count_files(layout.root / 'Vistel/test', '.jpg')}")
    print(f"  Vistel/test_vessel      : {_count_files(layout.root / 'Vistel/test_vessel', '.png')}")
    print(f"  FIRE control points     : {_count_files(layout.root / FIRE_CONTROL_POINTS_DIR_REL, '.txt')}")
    if args.create_output_dirs:
        created = layout.ensure_output_dirs()
        print("output dirs  : created")
        for directory in created:
            print(f"  {directory}")
    else:
        state = "present" if layout.processed_dir.is_dir() else "absent (run with --create-output-dirs or let a stage create it)"
        print(f"processed/   : {state}")
    return 0


if __name__ == "__main__":
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    raise SystemExit(main())
