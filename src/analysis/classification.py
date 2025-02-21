"""Classification metrics analysis for annotations."""

import warnings
from collections import defaultdict
from typing import Any, Dict, List, TypedDict, cast

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.analysis.base import AnalysisStep
from src.config import config
from src.schemas.automated_annotations_schema import Annotations
from src.schemas.metrics_schema import METRIC_TYPE_MAPPING
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ClassificationStats(TypedDict):
    """Results of classification metrics analysis."""

    # Overall accuracy (same for all averaging methods)
    accuracy: float  # Overall accuracy

    # Micro-averaged metrics (global calculation)
    micro_precision: float
    micro_recall: float
    micro_f1: float

    # Macro-averaged metrics (unweighted mean of per-class metrics)
    macro_precision: float
    macro_recall: float
    macro_f1: float

    # Weighted-averaged metrics (weighted by class support)
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float

    class_metrics: Dict[str, Dict[str, float]]  # Per-class metrics
    confusion_matrix: List[List[int]]  # Confusion matrix
    roc_auc: float  # ROC AUC (only for binary classification)
    metadata: Dict[str, str]  # Additional information


class ClassificationResult(TypedDict):
    """Results of classification analysis for all metrics."""

    boolean_metrics: Dict[str, Dict[str, ClassificationStats]]
    ordinal_metrics: Dict[str, Dict[str, ClassificationStats]]


class ClassificationAnalysis(AnalysisStep[ClassificationResult]):
    """Compute classification metrics between expert and non-expert annotations."""

    def __init__(self):
        """Initialize the classification analysis."""
        self.expert_id = config.evaluation.analysis.steps.correlation.expert_technique_id

    def _compute_classification_stats(
        self, expert_values: List[Any], other_values: List[Any], is_binary: bool = False
    ) -> ClassificationStats:
        """Compute classification metrics.

        Args:
            expert_values: List of expert's values (ground truth)
            other_values: List of non-expert's values (predictions)
            is_binary: Whether this is binary classification

        Returns:
            Dictionary containing classification metrics
        """
        if not expert_values or not other_values:
            return {
                "accuracy": 0.0,
                "micro_precision": 0.0,
                "micro_recall": 0.0,
                "micro_f1": 0.0,
                "macro_precision": 0.0,
                "macro_recall": 0.0,
                "macro_f1": 0.0,
                "weighted_precision": 0.0,
                "weighted_recall": 0.0,
                "weighted_f1": 0.0,
                "class_metrics": {},
                "confusion_matrix": [[0]],
                "roc_auc": 0.0,
                "metadata": {"warning": "No values available for analysis"},
            }

        try:
            metadata = {}

            # Convert to numpy arrays
            y_true = np.array(expert_values)
            y_pred = np.array(other_values)

            # Check for single class case
            unique_true = np.unique(y_true)
            unique_pred = np.unique(y_pred)
            is_single_class = (
                len(unique_true) == 1 and len(unique_pred) == 1 and unique_true[0] == unique_pred[0]
            )

            # Compute basic metrics
            with warnings.catch_warnings(record=True) as w:
                accuracy = accuracy_score(y_true, y_pred)
                if len(w) > 0:
                    metadata["accuracy_warning"] = str(w[-1].message)

            if is_single_class:
                metadata["note"] = f"Perfect agreement on single class: {unique_true[0]}"
                # Perfect agreement case - all metrics are 1.0
                result = {
                    "accuracy": 1.0,
                    "micro_precision": 1.0,
                    "micro_recall": 1.0,
                    "micro_f1": 1.0,
                    "macro_precision": 1.0,
                    "macro_recall": 1.0,
                    "macro_f1": 1.0,
                    "weighted_precision": 1.0,
                    "weighted_recall": 1.0,
                    "weighted_f1": 1.0,
                    "class_metrics": {
                        str(unique_true[0]): {
                            "accuracy": 1.0,
                            "precision": 1.0,
                            "recall": 1.0,
                            "f1": 1.0,
                            "support": len(y_true),
                        }
                    },
                    "confusion_matrix": [[len(y_true)]],
                    "roc_auc": 1.0 if is_binary else 0.0,
                    "metadata": {
                        "total_samples": str(len(expert_values)),
                        "n_classes": "1",
                        "note": f"Perfect agreement on single class: {unique_true[0]}",
                    },
                }
            else:
                # For binary classification
                if is_binary:
                    # Binary classification metrics (no averaging needed)
                    with warnings.catch_warnings(record=True) as w:
                        precision = precision_score(y_true, y_pred, zero_division=0)
                        recall = recall_score(y_true, y_pred, zero_division=0)
                        f1 = f1_score(y_true, y_pred, zero_division=0)
                        if len(w) > 0:
                            metadata["binary_metrics_warning"] = str(w[-1].message)

                    try:
                        with warnings.catch_warnings(record=True) as w:
                            roc_auc = roc_auc_score(y_true, y_pred)
                            if len(w) > 0:
                                metadata["roc_auc_warning"] = str(w[-1].message)
                    except Exception as e:
                        roc_auc = 0.0
                        metadata["roc_auc_error"] = str(e)

                    # Set all averaging methods to the same values for binary case
                    result = {
                        "accuracy": float(accuracy),
                        "micro_precision": float(precision),
                        "micro_recall": float(recall),
                        "micro_f1": float(f1),
                        "macro_precision": float(precision),
                        "macro_recall": float(recall),
                        "macro_f1": float(f1),
                        "weighted_precision": float(precision),
                        "weighted_recall": float(recall),
                        "weighted_f1": float(f1),
                        "roc_auc": float(roc_auc),
                    }
                else:
                    # Multi-class case - compute all averaging methods
                    with warnings.catch_warnings(record=True) as w:
                        result = {
                            "accuracy": float(accuracy),
                            # Micro averaging (global calculation)
                            "micro_precision": float(
                                precision_score(y_true, y_pred, average="micro", zero_division=0)
                            ),
                            "micro_recall": float(
                                recall_score(y_true, y_pred, average="micro", zero_division=0)
                            ),
                            "micro_f1": float(
                                f1_score(y_true, y_pred, average="micro", zero_division=0)
                            ),
                            # Macro averaging (unweighted mean of per-class)
                            "macro_precision": float(
                                precision_score(y_true, y_pred, average="macro", zero_division=0)
                            ),
                            "macro_recall": float(
                                recall_score(y_true, y_pred, average="macro", zero_division=0)
                            ),
                            "macro_f1": float(
                                f1_score(y_true, y_pred, average="macro", zero_division=0)
                            ),
                            # Weighted averaging (weighted by class support)
                            "weighted_precision": float(
                                precision_score(y_true, y_pred, average="weighted", zero_division=0)
                            ),
                            "weighted_recall": float(
                                recall_score(y_true, y_pred, average="weighted", zero_division=0)
                            ),
                            "weighted_f1": float(
                                f1_score(y_true, y_pred, average="weighted", zero_division=0)
                            ),
                            "roc_auc": 0.0,  # Not applicable for multi-class
                        }
                        if len(w) > 0:
                            metadata["multiclass_metrics_warning"] = str(w[-1].message)

                # Compute confusion matrix with all known labels
                all_classes = sorted(set(np.concatenate([unique_true, unique_pred])))
                with warnings.catch_warnings(record=True) as w:
                    cm = confusion_matrix(y_true, y_pred, labels=all_classes).tolist()
                    if len(w) > 0:
                        metadata["confusion_matrix_warning"] = str(w[-1].message)
                result["confusion_matrix"] = cm

                # Compute per-class metrics
                class_metrics = {}
                for cls in all_classes:
                    cls_str = str(cls)
                    y_true_binary = y_true == cls
                    y_pred_binary = y_pred == cls

                    with warnings.catch_warnings(record=True) as w:
                        # Add per-class accuracy and other metrics
                        class_accuracy = accuracy_score(y_true_binary, y_pred_binary)
                        class_precision = precision_score(
                            y_true_binary, y_pred_binary, zero_division=0
                        )
                        class_recall = recall_score(y_true_binary, y_pred_binary, zero_division=0)
                        class_f1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)
                        if len(w) > 0:
                            metadata[f"class_{cls}_metrics_warning"] = str(w[-1].message)

                    support = int(np.sum(y_true_binary))

                    class_metrics[cls_str] = {
                        "accuracy": float(class_accuracy),
                        "precision": float(class_precision),
                        "recall": float(class_recall),
                        "f1": float(class_f1),
                        "support": support,
                    }

                result["class_metrics"] = class_metrics
                result["metadata"] = {
                    "total_samples": str(len(expert_values)),
                    "n_classes": str(len(all_classes)),
                    "averaging_methods": "micro, macro, weighted",
                    **metadata,
                }

            return cast(ClassificationStats, result)

        except Exception as e:
            logger.warning(f"Error computing classification metrics: {e}")
            return {
                "accuracy": 0.0,
                "micro_precision": 0.0,
                "micro_recall": 0.0,
                "micro_f1": 0.0,
                "macro_precision": 0.0,
                "macro_recall": 0.0,
                "macro_f1": 0.0,
                "weighted_precision": 0.0,
                "weighted_recall": 0.0,
                "weighted_f1": 0.0,
                "class_metrics": {},
                "confusion_matrix": [[0]],
                "roc_auc": 0.0,
                "metadata": {"total_samples": str(len(expert_values)), "error": str(e)},
            }

    def analyze(self, annotations: Annotations) -> ClassificationResult:
        """Analyze classification metrics between expert and non-expert annotations.

        Args:
            annotations: The annotations to analyze

        Returns:
            Dictionary containing classification metrics for boolean and ordinal metrics
        """
        # Initialize data structures to collect values by metric
        metric_values: Dict[str, Dict[str, List[Any]]] = defaultdict(lambda: defaultdict(list))

        # Collect values by metric and technique
        for exercise in annotations.annotations.values():
            for metric_id, techniques in exercise.metrics.items():
                # Skip if expert annotation is missing
                if self.expert_id not in techniques:
                    continue

                expert_value = techniques[self.expert_id].score
                for technique_id, annotation in techniques.items():
                    if technique_id != self.expert_id:
                        # Store pairs of expert and non-expert values
                        metric_values[metric_id][technique_id].append(
                            (expert_value, annotation.score)
                        )

        # Compute classification metrics for each metric
        boolean_metrics: Dict[str, Dict[str, ClassificationStats]] = {}
        ordinal_metrics: Dict[str, Dict[str, ClassificationStats]] = {}

        for metric_id, technique_pairs in metric_values.items():
            metric_type = METRIC_TYPE_MAPPING.get(metric_id)
            if not metric_type:
                continue

            if metric_type == bool:
                boolean_metrics[metric_id] = {}
                for technique_id, pairs in technique_pairs.items():
                    if not pairs:
                        continue
                    expert_values, other_values = zip(*pairs)
                    boolean_metrics[metric_id][technique_id] = self._compute_classification_stats(
                        list(cast(List[bool], expert_values)),
                        list(cast(List[bool], other_values)),
                        is_binary=True,
                    )
            else:  # Enum metrics
                ordinal_metrics[metric_id] = {}
                for technique_id, pairs in technique_pairs.items():
                    if not pairs:
                        continue
                    expert_values, other_values = zip(*pairs)
                    # Convert enum values to their numeric representation
                    expert_nums = [
                        int(v.value) if hasattr(v, "value") else v for v in expert_values
                    ]
                    other_nums = [int(v.value) if hasattr(v, "value") else v for v in other_values]
                    ordinal_metrics[metric_id][technique_id] = self._compute_classification_stats(
                        expert_nums,
                        other_nums,
                        is_binary=False,
                    )

        return {
            "boolean_metrics": boolean_metrics,
            "ordinal_metrics": ordinal_metrics,
        }
