"""Step 14: export standard similarity files and run the team's unified evaluation.

The team's ``evaluation/`` package (pulled in commit 71b21d2) evaluates closed-set
identification under a fixed protocol:

* gallery = every ``reference`` row of ``manifest.csv`` (train + val),
* queries = every ``test`` row,
* identity label = ``group_id`` (FIRE: image pair; Vistel: eye),
* metrics = group-level / image-level Top-k & mAP + pairwise AUC / EER / TAR@FAR.

This script bridges our score matrices to that format:

1. ``--build-full``  compute the missing full query x reference matrices on the
   team preprocessing variants (``team_kp1024`` for XFeat and RootSIFT) with the
   cached team features.  In-house full matrices already exist from step 11 and
   the global descriptors are recomputed from the cached global features.
2. ``--export``       write ``<similarities>/<method>/<FIRE|Vistel>.npz`` in the
   standard format (query_ids / reference_ids / scores), re-ordered to the
   unified split's image order.
3. ``--evaluate``     call ``python -m evaluation --method file`` once per method
   and store the JSON report under ``outputs/unified_eval/reports``.
4. ``--collect``      flatten all reports into ``outputs/results/unified_eval_summary.csv``.

Nothing here changes the evaluator; it is used as-is.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from fundus_auth.config import DATA_ROOT, RESULT_DIR, SCORE_DIR, ensure_output_dirs
from fundus_auth.evaluate import make_view

# The unified evaluator reads manifest/splits through preprocess.common.paths.
os.environ.setdefault("FUNDUS_DATASET_ROOT", str(DATA_ROOT))

from evaluation.data import load_evaluation_split  # noqa: E402
from evaluation.similarity import write_similarity_npz  # noqa: E402
from preprocess.common.paths import DatasetLayout  # noqa: E402

EVAL_DIR = RESULT_DIR.parent / "unified_eval"
SIM_DIR = EVAL_DIR / "similarities"
REPORT_DIR = EVAL_DIR / "reports"

INHOUSE_KEYPOINT = ["sift", "sift_l2", "orb", "xfeat"]
GLOBAL_DESCRIPTORS = ["hog", "color", "lbp", "gabor"]
TEAM_METHODS = {
    "xfeat_team": ("team_kp1024", "xfeat"),
    "sift_team": ("team_kp1024", "sift"),
}
DATASET_DIR = {"fire": "FIRE", "vistel": "Vistel"}


# --------------------------------------------------------------------------- #
# full score matrices
# --------------------------------------------------------------------------- #
def team_full_path(dataset: str, variant: str, method: str) -> Path:
    return SCORE_DIR / f"{dataset}__team__{variant}__{method}__full.npz"


def build_full_team(dataset: str, variant: str, method: str, jobs: int, force: bool) -> Path:
    target = team_full_path(dataset, variant, method)
    if target.exists() and not force:
        print(f"skip existing {target.name}", flush=True)
        return target
    from fundus_auth.dataset import load_index
    from fundus_auth.features_dl_team import compute_pairwise_scores_team

    index = load_index(dataset)
    queries = index[index["role"] == "test"].sort_values("image_id").reset_index(drop=True)
    gallery = index[index["role"] == "reference"].sort_values("image_id").reset_index(drop=True)
    payload = compute_pairwise_scores_team(dataset, variant, method, queries, gallery, jobs=jobs)
    np.savez_compressed(target, **payload)
    print(f"saved {target} shape={payload['inliers'].shape}", flush=True)
    return target


# --------------------------------------------------------------------------- #
# unified split helpers
# --------------------------------------------------------------------------- #
def unified_split(dataset: str):
    layout = DatasetLayout.from_env(os.environ["FUNDUS_DATASET_ROOT"])
    return load_evaluation_split(layout, DATASET_DIR[dataset])


def plain_id(image_id: str) -> str:
    return str(image_id).split(":", 1)[-1]


def reorder_matrix(q_ids_src, g_ids_src, scores, q_ids_dst, g_ids_dst) -> np.ndarray:
    q_row = {plain_id(x): i for i, x in enumerate(q_ids_src)}
    g_col = {plain_id(x): j for j, x in enumerate(g_ids_src)}
    rows = [q_row[x] for x in q_ids_dst]
    cols = [g_col[x] for x in g_ids_dst]
    return np.asarray(scores[np.ix_(rows, cols)], dtype=np.float64)


def similarity_for(dataset: str, method: str):
    """Return (q_ids, g_ids, scores) for one method in the unified split order."""
    split = unified_split(dataset)
    q_ids = [s.image_id for s in split.queries]
    g_ids = [s.image_id for s in split.references]

    if method in INHOUSE_KEYPOINT:
        path = SCORE_DIR / f"{dataset}__keypoint__{method}__full.npz"
        with np.load(path, allow_pickle=True) as z:
            return q_ids, g_ids, reorder_matrix(z["query_ids"], z["gallery_ids"], z["inliers"], q_ids, g_ids)

    if method in TEAM_METHODS:
        variant, base = TEAM_METHODS[method]
        path = team_full_path(dataset, variant, base)
        with np.load(path, allow_pickle=True) as z:
            return q_ids, g_ids, reorder_matrix(z["query_ids"], z["gallery_ids"], z["inliers"], q_ids, g_ids)

    if method in GLOBAL_DESCRIPTORS:
        path = SCORE_DIR / f"{dataset}__keypoint__xfeat__full.npz"  # only used for id order
        with np.load(path, allow_pickle=True) as z:
            q_plain = [plain_id(x) for x in z["query_ids"]]
            g_plain = [plain_id(x) for x in z["gallery_ids"]]
        from fundus_auth.features_global import load_global_features

        image_ids, matrices = load_global_features(dataset)
        lookup = {plain_id(i): p for p, i in enumerate(image_ids)}
        q = matrices[method][[lookup[x] for x in q_plain]].astype(np.float32)
        g = matrices[method][[lookup[x] for x in g_plain]].astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-9
        g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
        scores = (q @ g.T).astype(np.float64)
        return q_ids, g_ids, reorder_matrix(q_plain, g_plain, scores, q_ids, g_ids)

    raise ValueError(f"unknown method: {method}")


ALL_METHODS = INHOUSE_KEYPOINT + list(TEAM_METHODS) + GLOBAL_DESCRIPTORS


def export_all(methods: list[str]) -> None:
    for method in methods:
        for dataset in ("fire", "vistel"):
            q_ids, g_ids, scores = similarity_for(dataset, method)
            out = SIM_DIR / method / f"{DATASET_DIR[dataset]}.npz"
            write_similarity_npz(out, q_ids, g_ids, scores)
            print(f"wrote {out} shape={scores.shape} q0={q_ids[0]} g0={g_ids[0]}", flush=True)


# --------------------------------------------------------------------------- #
# run the unified evaluator
# --------------------------------------------------------------------------- #
def run_evaluation(methods: list[str], dataset_root: str | None) -> None:
    env = os.environ.copy()
    env["FUNDUS_DATASET_ROOT"] = os.environ["FUNDUS_DATASET_ROOT"]
    for method in methods:
        out = REPORT_DIR / f"{method}.json"
        cmd = [
            sys.executable, "-m", "evaluation",
            "--method", "file",
            "--similarities-dir", str(SIM_DIR / method),
            "--method-name", method,
            "--dataset", "all",
            "--output", str(out),
        ]
        if dataset_root:
            cmd += ["--dataset-root", dataset_root]
        proc = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parents[1]), env=env,
                              capture_output=True, text=True)
        print(f"$ {' '.join(cmd[1:])}")
        print(proc.stdout.strip())
        if proc.returncode != 0:
            print(proc.stderr.strip(), file=sys.stderr)
            raise SystemExit(f"evaluation failed for {method}")


def collect(methods: list[str]) -> pd.DataFrame:
    rows = []
    for method in methods:
        path = REPORT_DIR / f"{method}.json"
        if not path.exists():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        for ds_name, payload in report["datasets"].items():
            m = payload["metrics"]
            g = m["group_level"]
            im = m["image_level"]
            v = m["verification"]
            row = {
                "dataset": ds_name,
                "method": method,
                "queries": payload["counts"]["queries"],
                "references": payload["counts"]["references"],
                "group_top1": g["top1"],
                "group_top5": g["top_k"].get("5", float("nan")),
                "group_top10": g["top_k"].get("10", float("nan")),
                "group_map": g["mAP"],
                "image_top1": im["top1"],
                "image_map": im["mAP"],
                "auc": v["auc"],
                "eer": v["eer"],
                "tar_at_far_0.01": v["tar_at_far"].get("0.01", float("nan")),
                "tar_at_far_0.05": v["tar_at_far"].get("0.05", float("nan")),
            }
            rows.append(row)
    df = pd.DataFrame(rows)
    out = RESULT_DIR / "unified_eval_summary.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out} rows={len(df)}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-full", action="store_true", help="compute team full matrices if missing")
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--dataset-root", default=None)
    args = parser.parse_args()
    ensure_output_dirs()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if args.build_full:
        for method in args.methods:
            if method in TEAM_METHODS:
                variant, base = TEAM_METHODS[method]
                for dataset in ("fire", "vistel"):
                    build_full_team(dataset, variant, base, args.jobs, args.force)
    if args.export:
        export_all(args.methods)
    if args.evaluate:
        run_evaluation(args.methods, args.dataset_root)
    if args.collect:
        df = collect(args.methods)
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
