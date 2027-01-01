"""Step 1: build the FIRE / Vistel index and freeze the val/test split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from fundus_auth.config import RESULT_DIR, ensure_output_dirs
from fundus_auth.dataset import build_and_save_index
from fundus_auth.splits import build_splits, get_partition


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-split", action="store_true", help="re-create outputs/splits.json")
    args = parser.parse_args()
    ensure_output_dirs()
    frames = build_and_save_index()
    splits = build_splits(force=args.force_split)

    rows = []
    for dataset in ("fire", "vistel"):
        frame = frames[dataset]
        rows.append(
            {
                "dataset": dataset,
                "images": len(frame),
                "unique_files": frame["md5"].nunique(),
                "eyes": frame["eye_id"].nunique(),
                "gallery_ref_images": int((frame["role"] == "reference").sum()),
                "query_images": int((frame["role"] == "test").sum()),
                "pairs_or_staff": frame["pair"].nunique(),
            }
        )
        for partition in ("val", "test"):
            queries, gallery = get_partition(dataset, partition, splits)
            rows.append(
                {
                    "dataset": dataset,
                    "partition": partition,
                    "queries": len(queries),
                    "query_eyes": queries["eye_id"].nunique(),
                    "gallery_images": len(gallery),
                    "gallery_eyes": gallery["eye_id"].nunique(),
                }
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULT_DIR / "dataset_overview.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
