"""Step 15: audit the unified evaluation labels and tune score calibration.

Why this script exists
----------------------
Step 14 feeds our score matrices to the team's ``evaluation/`` package.  On
Vistel every keypoint method reaches Top-1 = 1.000, while on FIRE all of them
collapse to about 0.27-0.31.  This script shows that the FIRE number is caused
by the label definition, not by retrieval failures:

* FIRE ``group_id`` in the manifest is the image *pair* name (A01 .. A134);
* but FIRE re-uses physical images across pairs: 49/134 test images are
  byte-identical (MD5) to a reference image that belongs to a *different*
  pair group, and every query's own-pair reference is a different photo of the
  same eye;
* a content-only method must rank the identical copy first, so those queries
  can never be Top-1 correct under pair labels.  Re-scoring the same matrix
  with eye-level labels (diagnostic only, not the official protocol) gives
  Top-1 about 0.99, AUC about 1.0.

It then explores a post-hoc tuning that is allowed under the official protocol:
per-query Z-score calibration (``z = (s - mean_row) / std_row``).  It is
strictly monotone inside each query row, so group/image Top-k and mAP are
unchanged, while pairwise verification metrics (AUC / EER / TAR@FAR) change
because scores become comparable across queries.

Outputs
-------
outputs/results/unified_eval_audit.csv
outputs/results/unified_eval_tuning.csv
outputs/unified_eval/similarities/{method}_znorm/{FIRE,Vistel}.npz
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from fundus_auth.config import DATA_ROOT, RESULT_DIR
from fundus_auth.dataset import load_index

os.environ.setdefault("FUNDUS_DATASET_ROOT", str(DATA_ROOT))

from evaluation.data import load_evaluation_split  # noqa: E402
from evaluation.metrics import MetricConfig, evaluate_scores  # noqa: E402
from evaluation.similarity import load_similarity_npz, write_similarity_npz  # noqa: E402
from preprocess.common.paths import DatasetLayout  # noqa: E402

EVAL_DIR = RESULT_DIR.parent / "unified_eval"
SIM_DIR = EVAL_DIR / "similarities"
DATASET_DIR = {"fire": "FIRE", "vistel": "Vistel"}
CFG = MetricConfig(top_k=(1, 5, 10), group_aggregation="max", far_targets=(0.01, 0.05))


def metrics_of(scores: np.ndarray, q_groups, g_groups) -> dict:
    m = evaluate_scores(scores, q_groups, g_groups, CFG)["metrics"]
    g = m["group_level"]
    v = m["verification"]
    return {
        "top1": g["top1"],
        "top5": g["top_k"].get("5"),
        "map": g["mAP"],
        "auc": v["auc"],
        "eer": v["eer"],
        "tar1": v["tar_at_far"].get("0.01"),
        "tar5": v["tar_at_far"].get("0.05"),
    }


def method_matrix(method: str, dataset: str):
    q_ids, g_ids, scores = load_similarity_npz(SIM_DIR / method / f"{DATASET_DIR[dataset]}.npz")
    return q_ids.tolist(), g_ids.tolist(), scores


def eye_groups(dataset: str, ids: list[str]) -> list[str]:
    idx = load_index(dataset).set_index("image_id")
    return [str(idx.loc[f"{dataset}:{i}", "eye_id"]) for i in ids]


def audit(methods: list[str]) -> pd.DataFrame:
    rows = []
    layout = DatasetLayout.from_env(os.environ["FUNDUS_DATASET_ROOT"])
    for dataset in ("fire", "vistel"):
        split = load_evaluation_split(layout, DATASET_DIR[dataset])
        idx = load_index(dataset)
        md5 = dict(zip(idx["image_id"], idx["md5"]))
        eyes = eye_groups(dataset, [s.image_id for s in split.queries])
        # duplicate copies of the query among gallery references
        gallery_md5 = [md5[f"{dataset}:{s.image_id}"] for s in split.references]
        identical = [md5[f"{dataset}:{q}"] in gallery_md5 for q in [s.image_id for s in split.queries]]
        for method in methods:
            q_ids, g_ids, scores = method_matrix(method, dataset)
            official = metrics_of(scores, split.query_groups, split.reference_groups)
            # diagnostic only: group by physical eye identity
            g_eyes = eye_groups(dataset, [s.image_id for s in split.references])
            eye_m = metrics_of(scores, eyes, g_eyes)
            pred = [g_ids[i] for i in scores.argmax(axis=1)]
            pred_eyes = eye_groups(dataset, pred)
            pred_groups = [p.rsplit("_", 1)[0] for p in pred]
            true_groups = list(split.query_groups)
            wrong = [i for i, (q, p) in enumerate(zip(true_groups, pred_groups)) if p != q]
            row = {
                "dataset": DATASET_DIR[dataset],
                "method": method,
                **{f"official_{k}": v for k, v in official.items()},
                **{f"eye_{k}": v for k, v in eye_m.items()},
                "queries": len(q_ids),
                "queries_with_identical_ref": int(sum(identical)) if dataset == "fire" else 0,
                "top1_errors": len(wrong),
                "errors_pred_same_eye": int(sum(1 for i in wrong if pred_eyes[i] == eyes[i])),
                "errors_pred_identical_md5": int(sum(1 for i in wrong if identical[i])) if dataset == "fire" else 0,
            }
            rows.append(row)
    df = pd.DataFrame(rows)
    out = RESULT_DIR / "unified_eval_audit.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out} rows={len(df)}")
    return df


def znorm(scores: np.ndarray) -> np.ndarray:
    mean = scores.mean(axis=1, keepdims=True)
    std = scores.std(axis=1, keepdims=True)
    return (scores - mean) / (std + 1e-9)


def tune(methods: list[str]) -> pd.DataFrame:
    rows = []
    layout = DatasetLayout.from_env(os.environ["FUNDUS_DATASET_ROOT"])
    for method in methods:
        for dataset in ("fire", "vistel"):
            q_ids, g_ids, scores = method_matrix(method, dataset)
            norm = znorm(scores)
            split = load_evaluation_split(layout, DATASET_DIR[dataset])
            q_groups, g_groups = split.query_groups, split.reference_groups
            for tag, mat in (("raw", scores), ("znorm", norm)):
                m = metrics_of(mat, q_groups, g_groups)
                rows.append({"dataset": DATASET_DIR[dataset], "method": method, "score": tag, **m})
            target = SIM_DIR / f"{method}_znorm"
            target.mkdir(parents=True, exist_ok=True)
            write_similarity_npz(target / f"{DATASET_DIR[dataset]}.npz", q_ids, g_ids, norm)
    df = pd.DataFrame(rows)
    out = RESULT_DIR / "unified_eval_tuning.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out} rows={len(df)}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["xfeat", "xfeat_team", "sift", "sift_team"])
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--tune", action="store_true")
    args = parser.parse_args()
    if args.audit:
        df = audit(args.methods)
        with pd.option_context("display.width", 220, "display.max_columns", 30):
            print(df.to_string(index=False))
    if args.tune:
        df = tune(args.methods)
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
