"""Classification metrics used throughout the thesis, computed from logits and integer labels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import torch
from sklearn.metrics import f1_score, recall_score, roc_auc_score


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy: float
    macro_f1: float
    per_class_recall: Tuple[float, ...]   # Ordered like dataset.class_names (index 0 = CNV)
    macro_auc: float                      # One-vs-rest, macro-averaged
    expected_calibration_error: float


def compute_expected_calibration_error(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    bin_count: int,
) -> float:
    """Expected calibration error using the top-label confidence and equal-width bins.

    ECE = sum over bins of (bin size / N) * |accuracy in bin - mean confidence in bin|.
    """
    confidences, predictions = probabilities.max(dim=1)
    prediction_is_correct = (predictions == labels).double()
    bin_edges = torch.linspace(0.0, 1.0, bin_count + 1, dtype=torch.double)

    expected_calibration_error = 0.0
    for lower_edge, upper_edge in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (confidences > lower_edge) & (confidences <= upper_edge)
        if in_bin.any():
            bin_weight = in_bin.double().mean().item()
            bin_gap = abs(prediction_is_correct[in_bin].mean().item()
                          - confidences[in_bin].mean().item())
            expected_calibration_error += bin_weight * bin_gap
    return expected_calibration_error


def compute_classification_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    number_of_classes: int,
    ece_bin_count: int,
) -> ClassificationMetrics:
    """Compute every protocol metric from raw logits of shape (N, C) and labels of shape (N,)."""
    probabilities = torch.softmax(logits.double(), dim=1)   # float64 keeps rows summing to 1
    predictions = probabilities.argmax(dim=1)

    labels_array = labels.numpy()
    predictions_array = predictions.numpy()
    class_indices = list(range(number_of_classes))

    per_class_recall = recall_score(
        labels_array, predictions_array, labels=class_indices, average=None, zero_division=0)

    return ClassificationMetrics(
        accuracy=float((predictions == labels).double().mean().item()),
        macro_f1=float(f1_score(
            labels_array, predictions_array, labels=class_indices,
            average="macro", zero_division=0)),
        per_class_recall=tuple(float(recall) for recall in per_class_recall),
        macro_auc=float(roc_auc_score(
            labels_array, probabilities.numpy(), multi_class="ovr",
            average="macro", labels=class_indices)),
        expected_calibration_error=compute_expected_calibration_error(
            probabilities, labels, ece_bin_count),
    )


def format_metrics_summary(metrics: ClassificationMetrics, class_names: Sequence[str]) -> str:
    """One-line human-readable summary for logs."""
    recall_text = ", ".join(
        f"{class_name}={recall:.4f}"
        for class_name, recall in zip(class_names, metrics.per_class_recall))
    return (f"accuracy={metrics.accuracy:.4f} macro_f1={metrics.macro_f1:.4f} "
            f"macro_auc={metrics.macro_auc:.4f} ece={metrics.expected_calibration_error:.4f} "
            f"| recall: {recall_text}")