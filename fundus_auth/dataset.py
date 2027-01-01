"""Dataset indexing.

FIRE (Fundus Image Registration Dataset)
----------------------------------------
The official FIRE dataset contains 129 retinal images forming 134 pairs; a
single eye may contribute several images and therefore several pairs.  The
course copy provides 134 ``reference/<pair>_1.jpg`` / ``test/<pair>_2.jpg``
files.  Because one physical image can occur under several pair names (byte
identical files), "pair name" is *not* the identity unit.  We recover the
underlying eye as a connected component of the graph in which two pairs are
linked when they share an image file (MD5).  This yields 42 eye identities.
An image record is labelled with both its pair name and its eye identity.

Vistel (staff fundus)
---------------------
Images follow ``vistel<staff>_<left|right>_<shot>.jpg``.  One eye identity is
``vistel<staff>_<left|right>``; two eyes belong to one staff member.  Shot 0
is the test image, shots 1..k are reference images (per the assignment).
Binary vessel masks are available for every image in ``*_vessel/``.
"""

from __future__ import annotations

import glob
import os
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .config import DATA_ROOT, INDEX_DIR, ensure_output_dirs
from .io_utils import md5_file

COLUMNS = [
    "dataset",
    "image_id",
    "eye_id",
    "eye_label",
    "staff",
    "pair",
    "shot",
    "role",
    "path",
    "vessel_path",
    "md5",
]


class _UnionFind:
    def __init__(self, items):
        self.parent = {item: item for item in items}

    def find(self, item):
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_fire_index(data_root: Path | None = None) -> pd.DataFrame:
    root = Path(data_root or DATA_ROOT) / "FIRE"
    ref_dir, test_dir = root / "reference", root / "test"
    if not ref_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(f"FIRE directories not found under {root}")

    ref_paths = sorted(ref_dir.glob("*_1.jpg"))
    test_paths = sorted(test_dir.glob("*_2.jpg"))
    if not ref_paths or not test_paths:
        raise FileNotFoundError(f"FIRE images not found under {root}")

    pairs = sorted({p.name[:-6] for p in ref_paths})
    ref_path = {p.name[:-6]: p for p in ref_paths}
    test_path = {p.name[:-6]: p for p in test_paths}
    missing = [p for p in pairs if p not in test_path]
    if missing:
        raise FileNotFoundError(f"FIRE pairs missing a test image: {missing}")

    # Group pairs into eyes: pairs sharing a byte-identical image belong to the
    # same physical eye (FIRE reuses images across pairs by design).
    uf = _UnionFind(pairs)
    md5_to_pairs: dict[str, set[str]] = defaultdict(set)
    ref_md5 = {p: md5_file(ref_path[p]) for p in pairs}
    test_md5 = {p: md5_file(test_path[p]) for p in pairs}
    for p in pairs:
        md5_to_pairs[ref_md5[p]].add(p)
        md5_to_pairs[test_md5[p]].add(p)
    for sharing in md5_to_pairs.values():
        sharing = sorted(sharing)
        for other in sharing[1:]:
            uf.union(sharing[0], other)

    components: dict[str, list[str]] = defaultdict(list)
    for p in pairs:
        components[uf.find(p)].append(p)

    eye_label = {}
    for idx, member_pairs in enumerate(sorted(components.values(), key=lambda v: min(v)), start=1):
        label = f"FIRE_EYE_{idx:02d}"
        for p in member_pairs:
            eye_label[p] = label

    rows = []
    for p in pairs:
        for shot, role, path, digest in (
            (1, "reference", ref_path[p], ref_md5[p]),
            (2, "test", test_path[p], test_md5[p]),
        ):
            rows.append(
                {
                    "dataset": "fire",
                    "image_id": f"fire:{p}_{shot}",
                    "eye_id": f"fire:{eye_label[p]}",
                    "eye_label": eye_label[p],
                    "staff": "",
                    "pair": p,
                    "shot": shot,
                    "role": role,
                    "path": str(path).replace("\\", "/"),
                    "vessel_path": "",
                    "md5": digest,
                }
            )
    frame = pd.DataFrame(rows, columns=COLUMNS).sort_values(["pair", "shot"]).reset_index(drop=True)
    return frame


def build_vistel_index(data_root: Path | None = None) -> pd.DataFrame:
    root = Path(data_root or DATA_ROOT) / "Vistel"
    test_dir, ref_dir = root / "test", root / "reference"
    test_vessel_dir, ref_vessel_dir = root / "test_vessel", root / "reference_vessel"
    if not test_dir.is_dir() or not ref_dir.is_dir():
        raise FileNotFoundError(f"Vistel directories not found under {root}")

    rows = []
    pattern = re.compile(r"^(vistel\d+)_(left|right)_(\d+)$")
    for role, directory, vessel_dir in (
        ("test", test_dir, test_vessel_dir),
        ("reference", ref_dir, ref_vessel_dir),
    ):
        for path in sorted(directory.glob("*.jpg")):
            match = pattern.match(path.stem)
            if not match:
                raise ValueError(f"unexpected Vistel filename: {path.name}")
            staff, side, shot = match.group(1), match.group(2), int(match.group(3))
            eye_label = f"{staff}_{side}"
            vessel = vessel_dir / f"{path.stem}.png"
            rows.append(
                {
                    "dataset": "vistel",
                    "image_id": f"vistel:{path.stem}",
                    "eye_id": f"vistel:{eye_label}",
                    "eye_label": eye_label,
                    "staff": staff,
                    "pair": eye_label,
                    "shot": shot,
                    "role": role,
                    "path": str(path).replace("\\", "/"),
                    "vessel_path": str(vessel).replace("\\", "/") if vessel.exists() else "",
                    "md5": md5_file(path),
                }
            )
    frame = pd.DataFrame(rows, columns=COLUMNS).sort_values(["pair", "role", "shot"]).reset_index(drop=True)

    # Sanity: every reference eye must have a test image, every test eye needs
    # at least one reference image.
    test_eyes = set(frame.loc[frame["role"] == "test", "eye_id"])
    ref_eyes = set(frame.loc[frame["role"] == "reference", "eye_id"])
    if test_eyes != ref_eyes:
        raise ValueError(
            f"Vistel eye sets differ between test/reference: {sorted(test_eyes ^ ref_eyes)}"
        )
    return frame


def build_and_save_index(data_root: Path | None = None) -> dict[str, pd.DataFrame]:
    ensure_output_dirs()
    frames = {
        "fire": build_fire_index(data_root),
        "vistel": build_vistel_index(data_root),
    }
    for name, frame in frames.items():
        frame.to_csv(INDEX_DIR / f"{name}_index.csv", index=False, encoding="utf-8-sig")
    return frames


def load_index(dataset: str) -> pd.DataFrame:
    path = INDEX_DIR / f"{dataset}_index.csv"
    if not path.exists():
        build_and_save_index()
    return pd.read_csv(path, dtype={"staff": str, "pair": str})


if __name__ == "__main__":
    built = build_and_save_index()
    for name, frame in built.items():
        n_eyes = frame["eye_id"].nunique()
        n_ref = (frame["role"] == "reference").sum()
        n_test = (frame["role"] == "test").sum()
        unique_md5 = frame["md5"].nunique()
        print(f"{name}: {len(frame)} images, {n_eyes} eyes, ref={n_ref}, test={n_test}, unique_md5={unique_md5}")
        print(frame.groupby("role")["eye_id"].nunique().to_string())
