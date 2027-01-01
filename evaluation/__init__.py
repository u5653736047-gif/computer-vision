"""闭集眼底图像身份识别评测框架。"""

from .data import ClosedSetError, load_evaluation_split
from .methods import FileSimilarityMethod, MockSimilarityMethod, SimilarityMethod
from .metrics import (
    DEFAULT_METRIC_CONFIG,
    MetricConfig,
    compute_metrics,
    evaluate_scores,
    equal_error_rate,
    roc_auc,
    tar_at_far,
    verification_metrics,
)
from .runner import evaluate_all, evaluate_dataset, write_report
from .schema import EvaluationSplit, Sample
from .similarity import load_similarity_npz, write_similarity_npz

__all__ = [
    "ClosedSetError",
    "EvaluationSplit",
    "FileSimilarityMethod",
    "MetricConfig",
    "DEFAULT_METRIC_CONFIG",
    "MockSimilarityMethod",
    "Sample",
    "SimilarityMethod",
    "compute_metrics",
    "equal_error_rate",
    "evaluate_all",
    "evaluate_dataset",
    "evaluate_scores",
    "load_evaluation_split",
    "load_similarity_npz",
    "roc_auc",
    "tar_at_far",
    "verification_metrics",
    "write_report",
    "write_similarity_npz",
]
