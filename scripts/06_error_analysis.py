"""Step 6: error analysis, duplicate-image diagnostics and failure montages."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from fundus_auth.config import ERROR_DIR, FIGURE_DIR, RESULT_DIR, ensure_output_dirs
from fundus_auth.dataset import load_index
from fundus_auth.evaluate import make_view
from fundus_auth.io_utils import imread
from fundus_auth.splits import get_partition, load_splits

MAIN_LABELS = ["sift", "sift_l2", "orb", "xfeat", "hog", "color", "lbp", "gabor"]


def load_scores(dataset: str, label: str, partition: str) -> dict | None:
    from fundus_auth.config import SCORE_DIR

    kp = SCORE_DIR / f"{dataset}__keypoint__{label}__{partition}.npz"
    gl = SCORE_DIR / f"{dataset}__global__{label}__{partition}.npz"
    if kp.exists():
        d = np.load(kp, allow_pickle=True)
        return {k: d[k] for k in d.files}, "inliers"
    if gl.exists():
        d = np.load(gl, allow_pickle=True)
        return {k: d[k] for k in d.files}, "score"
    return None


def outcome_frame(dataset: str, label: str, partition: str, tau: float, key: str, data: dict) -> pd.DataFrame:
    view = make_view(data[key], data["query_eye"], data["gallery_eye"])
    rows = []
    for i, qid in enumerate(data["query_ids"]):
        true_col = view.true_idx[i]
        cols = np.where(data["gallery_eye"] == data["query_eye"][i])[0]
        best_true_img = cols[np.argmax(data[key][i, cols])]
        pred_col = int(view.top1_idx[i])
        pred_eye = view.eyes[pred_col]
        cols_pred = np.where(data["gallery_eye"] == pred_eye)[0]
        best_pred_img = cols_pred[np.argmax(data[key][i, cols_pred])]
        accepted = bool(view.top1_score[i] >= tau)
        correct_id = bool(view.rank1[i])
        outcome = (
            "correct_accept" if (correct_id and accepted)
            else "false_reject" if (correct_id and not accepted)
            else "misidentification" if (not correct_id and accepted)
            else "rejected_wrong"
        )
        rows.append({
            "dataset": dataset, "label": label, "partition": partition, "query_id": str(qid),
            "true_eye": str(data["query_eye"][i]), "pred_eye": str(pred_eye),
            "genuine_score": float(view.genuine[i]), "top1_score": float(view.top1_score[i]),
            "tau": float(tau), "accepted": accepted, "rank1": correct_id, "outcome": outcome,
            "query_path": str(data["query_path"][i]),
            "true_gallery_id": str(data["gallery_ids"][best_true_img]),
            "true_gallery_path": str(data["gallery_path"][best_true_img]),
            "pred_gallery_id": str(data["gallery_ids"][best_pred_img]),
            "pred_gallery_path": str(data["gallery_path"][best_pred_img]),
        })
    return pd.DataFrame(rows)


def montage(rows: pd.DataFrame, out_path: Path, size: int = 280) -> None:
    tiles = []
    for _, r in rows.iterrows():
        panels = []
        for role, path, title in (
            ("query", r["query_path"], f"Q {Path(r['query_path']).stem}"),
            ("true", r["true_gallery_path"], f"true ref {Path(r['true_gallery_path']).stem}"),
            ("pred", r["pred_gallery_path"], f"pred ref {Path(r['pred_gallery_path']).stem}"),
        ):
            im = imread(path)
            im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
            cv2.putText(im, title, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
            panels.append(im)
        strip = np.hstack(panels)
        c1 = (0, 220, 0)
        cv2.putText(
            strip, f"{r['outcome']} | genuine={r['genuine_score']:.3f} top1={r['top1_score']:.3f} tau={r['tau']:.3f}",
            (4, strip.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c1, 1, cv2.LINE_AA,
        )
        tiles.append(strip)
    if tiles:
        canvas = np.vstack(tiles)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", canvas)[1].tofile(str(out_path))


def main() -> None:
    ensure_output_dirs()
    splits = load_splits()
    metrics = pd.read_csv(RESULT_DIR / "metrics_main.csv")
    summary_rows = []

    for dataset in ("fire", "vistel"):
        for label in MAIN_LABELS:
            for partition in ("val", "test"):
                loaded = load_scores(dataset, label, partition)
                if loaded is None:
                    continue
                data, key = loaded
                row = metrics[(metrics.dataset == dataset) & (metrics.label == label)
                              & (metrics.partition == partition)]
                if row.empty:
                    continue
                tau = float(row["tau"].iloc[0])
                frame = outcome_frame(dataset, label, partition, tau, key, data)
                counts = frame["outcome"].value_counts().to_dict()
                summary_rows.append({"dataset": dataset, "label": label, "partition": partition,
                                     "n": len(frame), **counts})
                frame.to_csv(RESULT_DIR / f"predictions_{dataset}_{label}_{partition}.csv",
                             index=False, encoding="utf-8-sig")
                if partition == "test":
                    if label in ("sift", "hog"):
                        errs = frame[frame["outcome"].isin(["misidentification", "false_reject"])]
                        sel = pd.concat([
                            errs[errs.outcome == "misidentification"].head(3),
                            errs[errs.outcome == "false_reject"].head(2),
                        ])
                        if not sel.empty:
                            montage(sel, ERROR_DIR / f"errors_{dataset}_{label}_test.jpg")

    pd.DataFrame(summary_rows).fillna(0).to_csv(
        RESULT_DIR / "outcome_counts.csv", index=False, encoding="utf-8-sig"
    )

    # ---- FIRE duplicate-image diagnostic ---------------------------------
    fire = load_index("fire")
    md5_by_id = dict(zip(fire["image_id"], fire["md5"]))
    diag_rows = []
    for partition in ("val", "test"):
        queries, gallery = get_partition("fire", partition, splits)
        gallery_md5 = set(gallery["image_id"].map(md5_by_id))
        dup_mask = queries["image_id"].map(md5_by_id).isin(gallery_md5).to_numpy()
        for label in MAIN_LABELS:
            loaded = load_scores("fire", label, partition)
            if loaded is None:
                continue
            data, key = loaded
            tau = float(metrics[(metrics.dataset == "fire") & (metrics.label == label)
                                & (metrics.partition == partition)]["tau"].iloc[0])
            for subset_name, mask in (("all", np.ones(len(dup_mask), bool)), ("no_exact_duplicate", ~dup_mask)):
                if mask.sum() == 0:
                    continue
                sub = dict(data)
                sub[key] = data[key][mask]
                for qk in ("query_ids", "query_eye", "query_path"):
                    sub[qk] = data[qk][mask]
                view = make_view(sub[key], sub["query_eye"], sub["gallery_eye"])
                at = view.at_threshold(tau)
                diag_rows.append({"partition": partition, "label": label, "subset": subset_name,
                                  "n_queries": int(mask.sum()), "rank1": at["rank1"],
                                  "auth_acc": at["auth_acc"], "auc": float(roc_auc_score(
                                      np.r_[np.ones(len(view.genuine)), np.zeros(len(view.impostor))],
                                      np.r_[view.genuine, view.impostor]))})
        diag_rows.append({"partition": partition, "label": "DUPLICATE_STATS", "subset": "queries_with_exact_dup_in_gallery",
                          "n_queries": int(dup_mask.sum()), "rank1": np.nan, "auth_acc": np.nan, "auc": np.nan})
    pd.DataFrame(diag_rows).to_csv(RESULT_DIR / "fire_duplicate_bias.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(summary_rows).fillna(0).to_string(index=False))
    print(pd.DataFrame(diag_rows).to_string(index=False))


if __name__ == "__main__":
    main()
