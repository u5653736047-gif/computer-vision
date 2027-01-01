"""Frozen validation / test split shared by every algorithm slot.

The split is defined once, written to ``outputs/splits.json`` and never
modified afterwards, so that the keypoint slot, the global-feature slot and
any later comparison are scored on exactly the same held-out samples.

FIRE
----
Identities are eyes (42 groups, see ``dataset.py``).  Eyes are split into two
disjoint halves by number of test pairs, balancing the pair counts.  The eye
that contains pair ``S07`` (36 pairs, the largest FIRE group) is forced into
the validation half so the frozen test half is not dominated by a single eye.

Vistel
------
Both eyes of a staff member always stay on the same side.  Ten staff members
(20 eyes) are drawn for validation and the remaining ten (20 eyes) form the
frozen test half.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import OUTPUT_DIR, SPLIT_SEED, ensure_output_dirs
from .dataset import load_index
from .io_utils import save_json

SPLIT_PATH = OUTPUT_DIR / "splits.json"


def _fire_split(index: pd.DataFrame) -> dict:
    pairs_per_eye = (
        index[index["role"] == "test"].groupby("eye_id")["pair"].nunique().to_dict()
    )
    eyes = sorted(pairs_per_eye)
    total_pairs = int(sum(pairs_per_eye.values()))

    anchor_eye = index.loc[index["pair"] == "S07", "eye_id"].iloc[0]
    remaining = [eye for eye in eyes if eye != anchor_eye]
    remaining.sort(key=lambda eye: (-pairs_per_eye[eye], eye))

    # Exact subset-sum over (pair count, eye count) of the remaining eyes.
    # Objective: balance both the number of pairs and the number of eyes
    # between val and test (val must include the anchor eye).
    # parent maps state -> (previous_state, eye_position)
    reachable: dict[tuple[int, int], tuple[tuple[int, int], int] | None] = {(0, 0): None}
    for pos, eye in enumerate(remaining):
        size = int(pairs_per_eye[eye])
        for (current_sum, current_count) in list(reachable):
            state = (current_sum + size, current_count + 1)
            if state not in reachable:
                reachable[state] = ((current_sum, current_count), pos)
    anchor_size = int(pairs_per_eye[anchor_eye])
    total_eyes = len(eyes)
    target_pairs = total_pairs / 2.0
    target_eyes = total_eyes / 2.0
    best_state = min(
        reachable,
        key=lambda st: (
            abs((st[0] + anchor_size) - target_pairs),
            abs((st[1] + 1) - target_eyes),
            st[0],
        ),
    )
    chosen_positions = []
    state = best_state
    while reachable[state] is not None:
        previous, pos = reachable[state]
        chosen_positions.append(pos)
        state = previous
    val_eyes = [anchor_eye] + [remaining[pos] for pos in sorted(chosen_positions)]
    test_eyes = [eye for eye in eyes if eye not in set(val_eyes)]
    val_pairs = int(sum(pairs_per_eye[e] for e in val_eyes))
    test_pairs = int(sum(pairs_per_eye[e] for e in test_eyes))
    return {
        "unit": "eye",
        "val_eyes": sorted(val_eyes),
        "test_eyes": sorted(test_eyes),
        "val_pairs": val_pairs,
        "test_pairs": test_pairs,
        "val_eye_count": len(val_eyes),
        "test_eye_count": len(test_eyes),
        "anchor_eye_in_val": anchor_eye,
        "note": "eye-level subset-sum on (pairs, eyes), S07 eye forced to val, test faces unseen eyes",
    }


def _vistel_split(index: pd.DataFrame) -> dict:
    staff = sorted(index["staff"].dropna().unique().tolist())
    rng = np.random.default_rng(SPLIT_SEED)
    permutation = [staff[i] for i in rng.permutation(len(staff))]
    val_staff = sorted(permutation[: len(staff) // 2])
    test_staff = sorted(permutation[len(staff) // 2 :])
    val_eyes = sorted(index.loc[index["staff"].isin(val_staff), "eye_id"].unique())
    test_eyes = sorted(index.loc[index["staff"].isin(test_staff), "eye_id"].unique())
    return {
        "unit": "staff (both eyes kept together)",
        "val_staff": val_staff,
        "test_staff": test_staff,
        "val_eyes": [e.split(":", 1)[1] for e in val_eyes],
        "test_eyes": [e.split(":", 1)[1] for e in test_eyes],
        "val_eyes_full": val_eyes,
        "test_eyes_full": test_eyes,
        "val_queries": int(len(val_eyes)),
        "test_queries": int(len(test_eyes)),
        "note": "staff-level random split with fixed seed; both eyes of a staff stay together",
    }


def build_splits(force: bool = False) -> dict:
    ensure_output_dirs()
    if SPLIT_PATH.exists() and not force:
        with open(SPLIT_PATH, "r", encoding="utf-8") as handle:
            return json.load(handle)
    fire = _fire_split(load_index("fire"))
    vistel = _vistel_split(load_index("vistel"))
    payload = {"seed": SPLIT_SEED, "frozen": True, "fire": fire, "vistel": vistel}
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    payload["sha256"] = hashlib.sha256(body).hexdigest()
    save_json(payload, SPLIT_PATH)
    return payload


def load_splits() -> dict:
    if not SPLIT_PATH.exists():
        return build_splits()
    with open(SPLIT_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


def get_partition(dataset: str, partition: str, splits: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (queries, gallery) frames for one dataset and split half.

    ``partition`` is ``"val"`` or ``"test"``.  Queries are the test-role images
    of the identities in the partition; gallery images are the reference-role
    images of the *same* identities (closed-set 1:N setup).
    """
    assert partition in {"val", "test"}
    splits = splits or load_splits()
    index = load_index(dataset)
    section = splits[dataset]
    eyes = section[f"{partition}_eyes_full"] if dataset == "vistel" else section[f"{partition}_eyes"]
    part = index[index["eye_id"].isin(set(eyes))]
    queries = part[part["role"] == "test"].sort_values("image_id").reset_index(drop=True)
    gallery = part[part["role"] == "reference"].sort_values("image_id").reset_index(drop=True)
    if queries.empty or gallery.empty:
        raise ValueError(f"empty {partition} partition for {dataset}")
    return queries, gallery


if __name__ == "__main__":
    splits = build_splits(force=True)
    print(json.dumps({k: v for k, v in splits.items() if k != "vistel"}, ensure_ascii=False, indent=1)[:1200])
    for dataset in ("fire", "vistel"):
        for partition in ("val", "test"):
            queries, gallery = get_partition(dataset, partition, splits)
            print(
                dataset,
                partition,
                "queries",
                len(queries),
                "eyes",
                queries["eye_id"].nunique(),
                "gallery",
                len(gallery),
                "gallery_eyes",
                gallery["eye_id"].nunique(),
            )
