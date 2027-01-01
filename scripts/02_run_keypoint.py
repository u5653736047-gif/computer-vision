"""Step 2: extract keypoint features and compute pairwise score matrices.

Examples
--------
python scripts/02_run_keypoint.py --dataset all --method sift --partitions val test
python scripts/02_run_keypoint.py --dataset fire vistel --method orb sift_l2 --partitions val test
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from fundus_auth.config import ensure_output_dirs
from fundus_auth.dataset import load_index
from fundus_auth.features_keypoint import (
    compute_pairwise_scores,
    extract_all_keypoints,
    load_scores,
    save_scores,
    score_path,
)
from fundus_auth.features_deep import (
    compute_pairwise_scores_xfeat,
    extract_all_xfeat,
)
from fundus_auth.splits import get_partition, load_splits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="+", default=["fire", "vistel"], choices=["fire", "vistel"])
    parser.add_argument(
        "--method", nargs="+", default=["sift"], choices=["sift", "sift_l2", "orb", "xfeat"]
    )
    parser.add_argument("--partitions", nargs="+", default=["val", "test"], choices=["val", "test"])
    parser.add_argument("--force", action="store_true", help="recompute score matrices even if cached")
    args = parser.parse_args()
    ensure_output_dirs()
    splits = load_splits()

    for dataset in args.dataset:
        index = load_index(dataset)
        for method in args.method:
            print(f"=== {dataset} / {method} : extracting features ===", flush=True)
            if method == "xfeat":
                extract_all_xfeat(dataset, index)
            else:
                extract_all_keypoints(dataset, index, method)
            for partition in args.partitions:
                queries, gallery = get_partition(dataset, partition, splits)
                target = score_path(dataset, method, partition)
                if target.exists() and not args.force:
                    print(f"skip existing {target.name}", flush=True)
                    continue
                started = time.time()
                if method == "xfeat":
                    payload = compute_pairwise_scores_xfeat(dataset, queries, gallery)
                else:
                    payload = compute_pairwise_scores(dataset, queries, gallery, method)
                payload["elapsed_sec"] = np.array([time.time() - started])
                save_scores(dataset, method, partition, payload)
                print(
                    f"saved {target.name}: pairs={payload['inliers'].size} "
                    f"elapsed={payload['elapsed_sec'][0]:.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
