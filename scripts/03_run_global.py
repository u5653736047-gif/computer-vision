"""Step 3: extract global descriptors and compute query x gallery score matrices.

Examples
--------
python scripts/03_run_global.py --dataset fire vistel
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from fundus_auth.config import SCORE_DIR, ensure_output_dirs
from fundus_auth.dataset import load_index
from fundus_auth.features_global import (
    DESCRIPTORS,
    extract_global_features,
    global_similarity,
)
from fundus_auth.splits import get_partition, load_splits


def score_path(dataset: str, descriptor: str, partition: str) -> Path:
    return SCORE_DIR / f"{dataset}__global__{descriptor}__{partition}.npz"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", default=["fire", "vistel"], choices=["fire", "vistel"])
    parser.add_argument("--partitions", nargs="+", default=["val", "test"], choices=["val", "test"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    ensure_output_dirs()
    splits = load_splits()

    for dataset in args.dataset:
        index = load_index(dataset)
        started = time.time()
        path = extract_global_features(dataset, index, force=args.force)
        print(f"[global/{dataset}] features ready: {path.name} ({time.time() - started:.1f}s)", flush=True)
        for partition in args.partitions:
            queries, gallery = get_partition(dataset, partition, splits)
            for descriptor in DESCRIPTORS:
                target = score_path(dataset, descriptor, partition)
                payload = global_similarity(dataset, queries, gallery, descriptor)
                payload["query_path"] = queries["path"].to_numpy(dtype=object)
                payload["gallery_path"] = gallery["path"].to_numpy(dtype=object)
                np.savez_compressed(target, **payload)
                print(
                    f"[global/{dataset}/{descriptor}/{partition}] scores {payload['score'].shape} -> {target.name}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
