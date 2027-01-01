"""Small I/O helpers: Unicode-safe image reading (Chinese data paths), hashes, JSON."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """Read an image from a path that may contain non-ASCII characters.

    ``cv2.imread`` fails on Chinese paths on Windows, so the file bytes are
    read with numpy and decoded with ``cv2.imdecode`` instead.
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, flags)
    if image is None:
        raise FileNotFoundError(f"cannot decode image: {path}")
    return image


def imwrite(path: str | Path, image: np.ndarray, params: list[int] | None = None) -> None:
    """Unicode-safe image writer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix or ".png"
    ok, buffer = cv2.imencode(suffix, image, params or [])
    if not ok:
        raise RuntimeError(f"failed to encode image: {path}")
    buffer.tofile(str(path))


def md5_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
