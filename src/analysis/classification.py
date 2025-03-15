"""Classification metrics analysis for annotations."""

import warnings
from collections import Counter, defaultdict
from typing import Any, Dict, List, TypedDict, cast

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.analysis.base import AnalysisStep
from src.config import config
from src.schemas.automated_annotations_schema import Annotations
from src.schemas.metrics_schema import (
    METRIC_TYPE_MAPPING,
    BloomLevel,
    DifficultyLevel,
    ExerciseRelevance,
    MetricEnum,
)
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
        self,
        expert_values: List[Any],
        other_values: List[Any],
        is_binary: bool = False,
        metric_type: Any = None,
        metric_id: str = None,
        technique_id: str = None,
    ) -> ClassificationStats:
        """Compute classification metrics with validation checks and detailed logging.

        Args:
            expert_values: List of expert values (ground truth)
            other_values: List of values to compare
            is_binary: Whether the values are binary (True/False)
            metric_type: The metric type for ordinal metrics
            metric_id: The metric ID for logging
            technique_id: The technique ID for logging

        Returns:
            Dictionary containing classification metrics
        """
        # Input validation
        if len(expert_values) != len(other_values):
            logger.warning(
                f"Length mismatch: expert ({len(expert_values)}) vs other ({len(other_values)})"
            )
            return self._empty_stats("Length mismatch between expert and other values")

        if not expert_values:
            return self._empty_stats("No valid values provided")

        # Log input distributions
        expert_dist = {str(k): v for k, v in Counter(expert_values).items()}
        other_dist = {str(k): v for k, v in Counter(other_values).items()}
        logger.debug(
            f"Input distributions for {metric_id}/{technique_id}:\n"
            f"Expert: {expert_dist}\n"
            f"Other:  {other_dist}"
        )

        if is_binary:
            # Convert to boolean and validate
            try:
                expert_bool = [bool(v) if v is not None else False for v in expert_values]
                other_bool = [bool(v) if v is not None else False for v in other_values]

                # Sanity check the conversion
                for i, (orig, conv) in enumerate(zip(expert_values, expert_bool)):
                    if str(orig).lower() in ("true", "false") and bool(orig) != conv:
                        logger.warning(
                            f"Suspicious boolean conversion at index {i}: {orig} -> {conv}"
                        )

                # Get confusion matrix for detailed analysis
                cm = confusion_matrix(expert_bool, other_bool, labels=[False, True])
                logger.debug(
                    f"Confusion Matrix for {metric_id}/{technique_id}:\n"
                    f"[[TN={cm[0,0]}, FP={cm[0,1]}],\n"
                    f" [FN={cm[1,0]}, TP={cm[1,1]}]]"
                )

                # Calculate per-class metrics with scikit-learn
                precision, recall, f1, support = precision_recall_fscore_support(
                    expert_bool,
                    other_bool,
                    labels=[False, True],
                    zero_division=1,  # In case of 0 support for a class, we set the metric to 1 (default is 0 in this case, but this gives counter-intuitive results)
                )

                # Manual calculation for validation
                tp, fp, tn, fn = cm[1, 1], cm[0, 1], cm[0, 0], cm[1, 0]
                manual_precision = [
                    tn / (tn + fn) if (tn + fn) > 0 else 0,  # False class
                    tp / (tp + fp) if (tp + fp) > 0 else 0,  # True class
                ]
                manual_recall = [
                    tn / (tn + fp) if (tn + fp) > 0 else 0,  # False class
                    tp / (tp + fn) if (tp + fn) > 0 else 0,  # True class
                ]
                manual_f1 = [
                    2 * (p * r) / (p + r) if (p + r) > 0 else 0
                    for p, r in zip(manual_precision, manual_recall)
                ]

                # Compare scikit-learn with manual calculations
                for i, label in enumerate([False, True]):
                    logger.debug(
                        f"Class {label} metrics comparison for {metric_id}/{technique_id}:\n"
                        f"scikit-learn: P={precision[i]:.3f}, R={recall[i]:.3f}, F1={f1[i]:.3f}\n"
                        f"manual calc: P={manual_precision[i]:.3f}, R={manual_recall[i]:.3f}, F1={manual_f1[i]:.3f}"
                    )

                    # Alert if there's a significant difference
                    if any(
                        abs(a - b) > 1e-6
                        for a, b in [
                            (precision[i], manual_precision[i]),
                            (recall[i], manual_recall[i]),
                            (f1[i], manual_f1[i]),
                        ]
                    ):
                        logger.warning(
                            f"Metric calculation mismatch for class {label} in {metric_id}/{technique_id}"
                        )

                # Calculate weighted averages
                weights = support / support.sum()
                weighted_precision = float(np.average(precision, weights=weights))
                weighted_recall = float(np.average(recall, weights=weights))
                weighted_f1 = float(np.average(f1, weights=weights))

                # Calculate macro averages
                macro_precision = float(np.mean(precision))
                macro_recall = float(np.mean(recall))
                macro_f1 = float(np.mean(f1))

                # Log final metrics
                logger.debug(
                    f"Final metrics for {metric_id}/{technique_id}:\n"
                    f"Weighted: P={weighted_precision:.3f}, R={weighted_recall:.3f}, F1={weighted_f1:.3f}\n"
                    f"Macro: P={macro_precision:.3f}, R={macro_recall:.3f}, F1={macro_f1:.3f}"
                )

                return {
                    "accuracy": float(accuracy_score(expert_bool, other_bool)),
                    "precision": {
                        "macro": macro_precision,
                        "weighted": weighted_precision,
                        "by_class": {str(c): float(p) for c, p in zip([False, True], precision)},
                    },
                    "recall": {
                        "macro": macro_recall,
                        "weighted": weighted_recall,
                        "by_class": {str(c): float(r) for c, r in zip([False, True], recall)},
                    },
                    "f1": {
                        "macro": macro_f1,
                        "weighted": weighted_f1,
                        "by_class": {str(c): float(f) for c, f in zip([False, True], f1)},
                    },
                    "support": {
                        "total": int(support.sum()),
                        "by_class": {str(c): int(s) for c, s in zip([False, True], support)},
                    },
                    "confusion_matrix": cm.tolist(),
                    "metadata": {
                        "calculation_method": "Binary classification with validation",
                        "manual_validation": "Performed and logged",
                        "distributions": {"expert": expert_dist, "other": other_dist},
                    },
                }
            except Exception as e:
                logger.error(f"Error in binary classification calculation: {e}")
                return self._empty_stats(f"Binary classification error: {e}")
        else:
            # Multi-class classification for ordinal metrics
            try:
                # Get all valid annotation values without filtering by isdigit()
                valid_annotation_values = set()
                if hasattr(metric_type, "get_valid_annotation_values"):
                    valid_annotation_values = metric_type.get_valid_annotation_values()

                # Log warning if no valid values were found
                if not valid_annotation_values:
                    logger.warning(
                        f"No valid annotation values found for metric type {metric_type.__name__ if hasattr(metric_type, '__name__') else type(metric_type).__name__} with ID {metric_id}"
                    )
                else:
                    logger.debug(
                        f"Found {len(valid_annotation_values)} valid annotation values for {metric_type.__name__ if hasattr(metric_type, '__name__') else type(metric_type).__name__}: {valid_annotation_values}"
                    )

                # Examine raw enum values in detail
                for i, (exp, oth) in enumerate(list(zip(expert_values, other_values))[:5]):
                    logger.debug(f"Example pair {i+1} detailed inspection:")

                    # Expert value details
                    logger.debug(f"  Expert value: type={type(exp).__name__}, repr={repr(exp)}")
                    if hasattr(exp, "value"):
                        logger.debug(
                            f"    value: type={type(exp.value).__name__}, repr={repr(exp.value)}"
                        )

                    # Other value details
                    logger.debug(f"  Other value: type={type(oth).__name__}, repr={repr(oth)}")
                    if hasattr(oth, "value"):
                        logger.debug(
                            f"    value: type={type(oth.value).__name__}, repr={repr(oth.value)}"
                        )

                # Log the actual values in the data before filtering
                logger.debug(
                    f"Raw expert values (first 10) for {metric_id}: {[str(v) + (f' ({v.value})' if hasattr(v, 'value') else '') for v in list(expert_values)[:10]]}"
                )
                logger.debug(
                    f"Raw other values (first 10) for {metric_id}: {[str(v) + (f' ({v.value})' if hasattr(v, 'value') else '') for v in list(other_values)[:10]]}"
                )

                # Extract values from MetricEnum objects if needed
                expert_str = []
                expert_filtered_count = 0
                for e in expert_values:
                    # Handle both direct string values and objects with a value attribute
                    if hasattr(e, "value"):
                        value = e.value
                    else:
                        value = str(e)  # Convert to string if it's a direct value

                    if value in valid_annotation_values:
                        expert_str.append(value)
                    else:
                        expert_str.append(None)
                        expert_filtered_count += 1
                        logger.debug(
                            f"  - Expert value filtered: {value} (not in {valid_annotation_values})"
                        )

                other_str = []
                other_filtered_count = 0
                for o in other_values:
                    # Handle both direct string values and objects with a value attribute
                    if hasattr(o, "value"):
                        value = o.value
                    else:
                        value = str(o)  # Convert to string if it's a direct value

                    if value in valid_annotation_values:
                        other_str.append(value)
                    else:
                        other_str.append(None)
                        other_filtered_count += 1
                        logger.debug(
                            f"  - Other value filtered: {value} (not in {valid_annotation_values})"
                        )

                # Detailed filtering statistics
                logger.debug(
                    f"Conversion stats for {metric_id}/{technique_id}: "
                    + f"Expert filtered: {expert_filtered_count}/{len(expert_values)} "
                    + f"({expert_filtered_count/len(expert_values)*100:.1f}%), "
                    + f"Other filtered: {other_filtered_count}/{len(other_values)} "
                    + f"({other_filtered_count/len(other_values)*100:.1f}%)"
                )

                # Create valid pairs (both values are not None)
                valid_pairs = [
                    (e, o) for e, o in zip(expert_str, other_str) if e is not None and o is not None
                ]

                # Log information about filtering
                logger.debug(
                    f"After filtering: {len(valid_pairs)} valid pairs out of {len(expert_values)} total pairs "
                    + f"({len(valid_pairs)/len(expert_values)*100 if len(expert_values) > 0 else 0:.1f}%)"
                )

                # If no valid pairs, skip computation and log a warning
                if not valid_pairs:
                    logger.warning(
                        f"No valid pairs remained after filtering for metric {metric_id} and technique {technique_id}"
                    )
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
                        "confusion_matrix": [],
                        "roc_auc": 0.0,
                        "metadata": {
                            "warning": f"No valid pairs remained after filtering for metric {metric_id} and technique {technique_id}",
                            "total_pairs": str(len(expert_values)),
                            "valid_pairs": "0",
                        },
                    }

                expert_filtered, other_filtered = zip(*valid_pairs)

                # Get all unique values from the data and any other valid values
                unique_classes = sorted(set(expert_filtered) | set(other_filtered))

                # Add any valid metric values that weren't in the data
                if hasattr(metric_type, "get_valid_annotation_values"):
                    try:
                        # Include all valid annotation values in unique_classes
                        unique_classes = sorted(set(unique_classes) | valid_annotation_values)
                    except (ValueError, AttributeError) as e:
                        logger.debug(f"Could not include all valid annotation values: {e}")

                # Create a mapping from string values to integer indices for sklearn
                # This is crucial for handling non-numeric values like "nA"
                value_to_index = {val: idx for idx, val in enumerate(unique_classes)}

                # Convert strings to indices for sklearn
                expert_indices = [value_to_index[val] for val in expert_filtered]
                other_indices = [value_to_index[val] for val in other_filtered]

                # Compute confusion matrix with all classes (using indices)
                label_indices = list(range(len(unique_classes)))
                cm = confusion_matrix(expert_indices, other_indices, labels=label_indices)

                # Compute precision, recall, F1 score for each class
                try:
                    precision, recall, f1, support = precision_recall_fscore_support(
                        expert_indices, other_indices, labels=label_indices, zero_division=0
                    )

                    # Compute accuracy
                    accuracy = accuracy_score(expert_indices, other_indices)

                    # Format results as dictionaries, using string values not indices
                    by_class_precision = {
                        str(c): float(p) for c, p in zip(unique_classes, precision)
                    }
                    by_class_recall = {str(c): float(r) for c, r in zip(unique_classes, recall)}
                    by_class_f1 = {str(c): float(f) for c, f in zip(unique_classes, f1)}
                    by_class_support = {str(c): int(s) for c, s in zip(unique_classes, support)}

                    # Compute macro and weighted averages
                    macro_precision = float(np.mean(precision))
                    macro_recall = float(np.mean(recall))
                    macro_f1 = float(np.mean(f1))

                    weighted_precision = float(np.average(precision, weights=support))
                    weighted_recall = float(np.average(recall, weights=support))
                    weighted_f1 = float(np.average(f1, weights=support))

                    # Combine all metrics for the final result
                    precision_dict = {
                        "macro": macro_precision,
                        "weighted": weighted_precision,
                        "by_class": by_class_precision,
                    }
                    recall_dict = {
                        "macro": macro_recall,
                        "weighted": weighted_recall,
                        "by_class": by_class_recall,
                    }
                    f1_dict = {
                        "macro": macro_f1,
                        "weighted": weighted_f1,
                        "by_class": by_class_f1,
                    }
                    support_dict = {"total": int(sum(support)), "by_class": by_class_support}

                    # Format confusion matrix as list of lists
                    confusion_matrix_list = cm.tolist()

                    return {
                        "accuracy": float(accuracy),
                        "precision": precision_dict,
                        "recall": recall_dict,
                        "f1": f1_dict,
                        "support": support_dict,
                        "confusion_matrix": confusion_matrix_list,
                        "metadata": {
                            "unique_classes": [str(c) for c in unique_classes],
                            "calculation_method": "Values mapped to indices for classification calculation",
                            "note": "Classification metrics use mapped indices for non-digit values like 'nA'",
                            "na_handling": "'nA' values are treated as a distinct category for classification metrics",
                        },
                    }
                except Exception as e:
                    logger.warning(f"Error computing ordinal classification metrics: {e}")
                    return {
                        "accuracy": 0.0,
                        "precision": {"macro": 0.0, "weighted": 0.0, "by_class": {}},
                        "recall": {"macro": 0.0, "weighted": 0.0, "by_class": {}},
                        "f1": {"macro": 0.0, "weighted": 0.0, "by_class": {}},
                        "support": {"total": 0, "by_class": {}},
                        "confusion_matrix": [],
                        "metadata": {"error": f"Error computing ordinal metrics: {e}"},
                    }
            except Exception as e:
                logger.warning(f"Error converting ordinal values: {e}")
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
                    "confusion_matrix": [],
                    "roc_auc": 0.0,
                    "metadata": {"error": f"Error converting ordinal values: {e}"},
                }

    def _empty_stats(self, error_message: str) -> ClassificationStats:
        """Create empty statistics with error message."""
        return {
            "accuracy": 0.0,
            "precision": {"macro": 0.0, "weighted": 0.0, "by_class": {}},
            "recall": {"macro": 0.0, "weighted": 0.0, "by_class": {}},
            "f1": {"macro": 0.0, "weighted": 0.0, "by_class": {}},
            "support": {"total": 0, "by_class": {}},
            "confusion_matrix": [],
            "metadata": {"error": error_message},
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

            # Debug log for all metric types
            logger.debug(
                f"Raw metric values for {metric_id} ({metric_type.__name__ if hasattr(metric_type, '__name__') else type(metric_type).__name__}):"
            )
            for technique_id, pairs in list(technique_pairs.items())[
                :1
            ]:  # Just log first technique for brevity
                if pairs:
                    # Log the first few pairs to understand the data format
                    logger.debug(f"  Sample raw pairs for technique {technique_id} (first 5):")
                    for i, (expert, other) in enumerate(pairs[:5]):
                        logger.debug(
                            f"    Pair {i+1}: expert={type(expert).__name__}:{repr(expert)}, other={type(other).__name__}:{repr(other)}"
                        )
                        if hasattr(expert, "value"):
                            logger.debug(
                                f"      expert.value={type(expert.value).__name__}:{repr(expert.value)}"
                            )
                        if hasattr(other, "value"):
                            logger.debug(
                                f"      other.value={type(other.value).__name__}:{repr(other.value)}"
                            )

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
                        metric_type=metric_type,
                        metric_id=metric_id,
                        technique_id=technique_id,
                    )
            else:  # Enum metrics
                ordinal_metrics[metric_id] = {}
                for technique_id, pairs in technique_pairs.items():
                    if not pairs:
                        continue
                    expert_values, other_values = zip(*pairs)

                    ordinal_metrics[metric_id][technique_id] = self._compute_classification_stats(
                        list(expert_values),
                        list(other_values),
                        is_binary=False,
                        metric_type=metric_type,
                        metric_id=metric_id,
                        technique_id=technique_id,
                    )

        return {
            "boolean_metrics": boolean_metrics,
            "ordinal_metrics": ordinal_metrics,
        }
