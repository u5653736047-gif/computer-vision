"""Evaluation protocol, threshold tuning and metrics.

Protocol (closed-set 1:N authentication with reject option)
-----------------------------------------------------------
For a partition (validation or frozen test) we have ``Q`` query images and a
gallery of reference images.  Each image carries an eye identity.  For a
query ``q`` and gallery eye ``e`` the identity score is the maximum pairwise
score over all gallery images of eye ``e``::

    S_id(q, e) = max_{g in gallery, eye(g) = e} s(q, g)

* Rank-1 identification accuracy: top-1 eye equals the true eye.
* Verification trials: genuine score ``g_q = S_id(q, true_eye)``, impostor
  score ``b_q = max_{e != true_eye} S_id(q, e)``.  This yields TPR/FPR
  curves, AUC and EER.
* Threshold tau is tuned **only on the validation split** by maximising
  Youden's J = TPR(tau) - FPR(tau).  It is then frozen and applied to the
  test split:
      accept  <=> top-1 identity score >= tau
      correct <=> accepted AND top-1 eye equals the true eye
  ``auth_acc`` = fraction of queries that are accepted with the correct
  identity; rank-1 accuracy is the threshold-free upper bound.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def identity_matrix(score: np.ndarray, query_eye: np.ndarray, gallery_eye: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Collapse a Q x G pairwise matrix into a Q x E identity score matrix."""
    score = np.asarray(score, dtype=np.float64)
    eyes = sorted(set(gallery_eye.tolist()))
    eye_pos = {eye: idx for idx, eye in enumerate(eyes)}
    out = np.full((score.shape[0], len(eyes)), -np.inf, dtype=np.float64)
    for eye, column in eye_pos.items():
        cols = np.where(gallery_eye == eye)[0]
        out[:, column] = score[:, cols].max(axis=1)
    return out, eyes


@dataclass
class ScoreView:
    identity: np.ndarray  # Q x E
    eyes: list[str]
    true_idx: np.ndarray
    genuine: np.ndarray
    impostor: np.ndarray
    top1_idx: np.ndarray
    top1_score: np.ndarray
    rank1: np.ndarray  # bool per query

    def at_threshold(self, tau: float) -> dict:
        accepted = self.top1_score >= tau
        correct = self.rank1 & accepted
        return {
            "tau": float(tau),
            "auth_acc": float(correct.mean()),
            "rank1": float(self.rank1.mean()),
            "tpr": float((self.genuine >= tau).mean()),
            "fpr": float((self.impostor >= tau).mean()),
            "frr": float((self.genuine < tau).mean()),
            "accepted_rate": float(accepted.mean()),
            "correct_accepts": int(correct.sum()),
            "false_rejects": int((self.rank1 & ~accepted).sum()),
            "misidentifications": int((~self.rank1 & accepted).sum()),
            "rejected_errors": int((~self.rank1 & ~accepted).sum()),
        }


def make_view(score: np.ndarray, query_eye: np.ndarray, gallery_eye: np.ndarray) -> ScoreView:
    identity, eyes = identity_matrix(score, query_eye, gallery_eye)
    eye_pos = {eye: idx for idx, eye in enumerate(eyes)}
    true_idx = np.array([eye_pos[eye] for eye in query_eye], dtype=int)
    rows = np.arange(len(query_eye))
    genuine = identity[rows, true_idx]
    masked = identity.copy()
    masked[rows, true_idx] = -np.inf
    impostor = masked.max(axis=1)
    top1_idx = identity.argmax(axis=1)
    top1_score = identity.max(axis=1)
    rank1 = top1_idx == true_idx
    return ScoreView(identity, eyes, true_idx, genuine, impostor, top1_idx, top1_score, rank1)


def verification_metrics(view: ScoreView) -> dict:
    n = len(view.genuine)
    labels = np.concatenate([np.ones(n), np.zeros(n)])
    scores = np.concatenate([view.genuine, view.impostor])
    auc = float(roc_auc_score(labels, scores))
    fpr, tpr, thresholds = roc_curve(labels, scores)
    # EER: point where FAR and FRR cross (interpolate on the ROC curve).
    fnr = 1.0 - tpr
    idx = int(np.argmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    return {
        "auc": auc,
        "eer": eer,
        "eer_threshold": float(thresholds[idx]),
        "roc_fpr": fpr,
        "roc_tpr": tpr,
        "roc_thresholds": thresholds,
    }


def tune_threshold(genuine: np.ndarray, impostor: np.ndarray, objective: str = "youden_j") -> dict:
    """Grid search over candidate thresholds; accept iff score >= tau."""
    scores = np.unique(np.concatenate([genuine, impostor]))
    if scores.size == 0:
        return {"tau": 0.0, "j": 0.0, "tpr": 0.0, "fpr": 0.0}
    # Candidate thresholds: every observed score (accept >= score).
    taus = scores
    tpr = (genuine[None, :] >= taus[:, None]).mean(axis=1)
    fpr = (impostor[None, :] >= taus[:, None]).mean(axis=1)
    j = tpr - fpr
    if objective == "youden_j":
        best_score = j
    elif objective == "accuracy":  # balanced verification accuracy
        best_score = 0.5 * (tpr + (1.0 - fpr))
    else:
        raise ValueError(objective)
    best = float(best_score.max())
    candidates = np.where(np.isclose(best_score, best, atol=1e-12))[0]
    # Prefer the candidate closest to the EER threshold (most balanced), then
    # the higher threshold (more conservative -> fewer false accepts).
    fnr = 1.0 - tpr
    balance = np.abs(fnr - fpr)
    chosen = int(min(candidates, key=lambda i: (balance[i], -taus[i])))
    return {
        "tau": float(taus[chosen]),
        "j": float(j[chosen]),
        "tpr": float(tpr[chosen]),
        "fpr": float(fpr[chosen]),
        "objective": objective,
    }


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    margin = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return float(max(0.0, center - margin)), float(min(1.0, center + margin))


def bootstrap_ci(correct: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    correct = np.asarray(correct, dtype=np.float64)
    n = len(correct)
    if n == 0:
        return (0.0, 0.0)
    draws = rng.integers(0, n, size=(n_boot, n))
    means = correct[draws].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
