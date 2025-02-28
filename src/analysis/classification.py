"""Classification metrics analysis for annotations."""

import warnings
from collections import defaultdict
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
        """Compute classification metrics.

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
        if len(expert_values) != len(other_values):
            logger.warning(
                f"Length mismatch: expert ({len(expert_values)}) vs other ({len(other_values)})"
            )
            return {
                "accuracy": 0.0,
                "precision": {"macro": 0.0, "weighted": 0.0, "by_class": {}},
                "recall": {"macro": 0.0, "weighted": 0.0, "by_class": {}},
                "f1": {"macro": 0.0, "weighted": 0.0, "by_class": {}},
                "support": {"total": 0, "by_class": {}},
                "confusion_matrix": [],
                "metadata": {"warning": "Length mismatch between expert and other values"},
            }

        if not expert_values:
            return {
                "accuracy": 0.0,
                "precision": {"macro": 0.0, "weighted": 0.0, "by_class": {}},
                "recall": {"macro": 0.0, "weighted": 0.0, "by_class": {}},
                "f1": {"macro": 0.0, "weighted": 0.0, "by_class": {}},
                "support": {"total": 0, "by_class": {}},
                "confusion_matrix": [],
                "metadata": {"warning": "No valid values provided"},
            }

        # For binary classification, make sure we have both classes represented
        if is_binary:
            # Handle potential non-boolean types
            expert_bool = [bool(v) if v is not None else False for v in expert_values]
            other_bool = [bool(v) if v is not None else False for v in other_values]

            # Get unique classes (should be True and False for binary)
            unique_classes = sorted(set(expert_bool) | set(other_bool))

            # Compute metrics - handle edge case when only one class is present
            if len(unique_classes) <= 1:
                logger.info(f"Only one class present in binary data: {unique_classes}")
                only_class = unique_classes[0] if unique_classes else None
                accuracy = 1.0 if all(e == o for e, o in zip(expert_bool, other_bool)) else 0.0

                # Create a metrics response with only the present class
                class_metrics = {
                    str(only_class): {"p": 1.0, "r": 1.0, "f1": 1.0, "support": len(expert_bool)}
                }

                return {
                    "accuracy": accuracy,
                    "precision": {"macro": 1.0, "weighted": 1.0, "by_class": class_metrics},
                    "recall": {"macro": 1.0, "weighted": 1.0, "by_class": class_metrics},
                    "f1": {"macro": 1.0, "weighted": 1.0, "by_class": class_metrics},
                    "support": {
                        "total": len(expert_bool),
                        "by_class": {str(only_class): len(expert_bool)},
                    },
                    "confusion_matrix": [[len(expert_bool)]],
                    "metadata": {"warning": "Only one class present in data"},
                }

            # Compute confusion matrix and metrics
            try:
                cm = confusion_matrix(expert_bool, other_bool, labels=[False, True])
                classification_report = self._compute_binary_classification_report(
                    expert_bool, other_bool
                )
                return classification_report
            except Exception as e:
                logger.warning(f"Error computing binary classification metrics: {e}")
                return {
                    "accuracy": 0.0,
                    "precision": {"macro": 0.0, "weighted": 0.0, "by_class": {}},
                    "recall": {"macro": 0.0, "weighted": 0.0, "by_class": {}},
                    "f1": {"macro": 0.0, "weighted": 0.0, "by_class": {}},
                    "support": {"total": 0, "by_class": {}},
                    "confusion_matrix": [],
                    "metadata": {"error": f"Error computing binary metrics: {e}"},
                }
        else:
            # Multi-class classification for ordinal metrics
            # Convert to integers for sklearn compatibility
            try:
                # Get valid annotation values that are numeric
                valid_numeric_values = set()
                if hasattr(metric_type, "get_valid_annotation_values"):
                    valid_numeric_values = {
                        val for val in metric_type.get_valid_annotation_values() if val.isdigit()
                    }

                # Log warning if no valid numeric values were found
                if not valid_numeric_values:
                    logger.warning(
                        f"No valid numeric values found for metric type {metric_type.__name__ if hasattr(metric_type, '__name__') else type(metric_type).__name__} with ID {metric_id}"
                    )
                else:
                    logger.debug(
                        f"Found {len(valid_numeric_values)} valid numeric values for {metric_type.__name__ if hasattr(metric_type, '__name__') else type(metric_type).__name__}: {valid_numeric_values}"
                    )

                # Examine raw enum values in detail
                for i, (exp, oth) in enumerate(list(zip(expert_values, other_values))[:5]):
                    logger.debug(f"Example pair {i+1} detailed inspection:")

                    # Expert value details
                    logger.debug(f"  Expert value: type={type(exp).__name__}, repr={repr(exp)}")
                    if hasattr(exp, "value"):
                        logger.debug(
                            f"    value: type={type(exp.value).__name__}, repr={repr(exp.value)}, isdigit={exp.value.isdigit() if isinstance(exp.value, str) else False}"
                        )

                    # Other value details
                    logger.debug(f"  Other value: type={type(oth).__name__}, repr={repr(oth)}")
                    if hasattr(oth, "value"):
                        logger.debug(
                            f"    value: type={type(oth.value).__name__}, repr={repr(oth.value)}, isdigit={oth.value.isdigit() if isinstance(oth.value, str) else False}"
                        )

                # Log the actual values in the data before filtering
                logger.debug(
                    f"Raw expert values (first 10) for {metric_id}: {[str(v) + (f' ({v.value})' if hasattr(v, 'value') else '') for v in list(expert_values)[:10]]}"
                )
                logger.debug(
                    f"Raw other values (first 10) for {metric_id}: {[str(v) + (f' ({v.value})' if hasattr(v, 'value') else '') for v in list(other_values)[:10]]}"
                )

                # Convert values, filtering to only include valid numeric annotations
                expert_int = []
                expert_filtered_count = 0
                for e in expert_values:
                    # Handle both direct string values and objects with a value attribute
                    if hasattr(e, "value"):
                        value = e.value
                    else:
                        value = str(e)  # Convert to string if it's a direct value

                    if value in valid_numeric_values:
                        expert_int.append(int(value))
                    else:
                        expert_int.append(None)
                        expert_filtered_count += 1
                        logger.debug(
                            f"  - Expert value filtered: {value} (not in {valid_numeric_values})"
                        )

                other_int = []
                other_filtered_count = 0
                for o in other_values:
                    # Handle both direct string values and objects with a value attribute
                    if hasattr(o, "value"):
                        value = o.value
                    else:
                        value = str(o)  # Convert to string if it's a direct value

                    if value in valid_numeric_values:
                        other_int.append(int(value))
                    else:
                        other_int.append(None)
                        other_filtered_count += 1
                        logger.debug(
                            f"  - Other value filtered: {value} (not in {valid_numeric_values})"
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
                    (e, o) for e, o in zip(expert_int, other_int) if e is not None and o is not None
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

                # Get unique classes from data
                unique_classes = sorted(set(expert_filtered) | set(other_filtered))

                # Add any valid metric values that weren't in the data
                metric_type_instance = None
                for mt in (BloomLevel, DifficultyLevel, ExerciseRelevance):
                    if any(isinstance(v, mt) for v in expert_values):
                        metric_type_instance = mt
                        break

                if metric_type_instance and hasattr(
                    metric_type_instance, "get_valid_annotation_values"
                ):
                    try:
                        valid_annotation_values = {
                            int(val)
                            for val in metric_type_instance.get_valid_annotation_values()
                            if val.isdigit()
                        }
                        # Add any missing valid values to unique_classes
                        unique_classes = sorted(set(unique_classes) | valid_annotation_values)
                    except (ValueError, AttributeError) as e:
                        logger.debug(f"Could not parse valid annotation values: {e}")

                # Compute confusion matrix with all classes
                cm = confusion_matrix(expert_filtered, other_filtered, labels=unique_classes)

                # Compute precision, recall, F1 score for each class
                try:
                    precision, recall, f1, support = precision_recall_fscore_support(
                        expert_filtered, other_filtered, labels=unique_classes, zero_division=0
                    )

                    # Compute accuracy
                    accuracy = accuracy_score(expert_filtered, other_filtered)

                    # Format results as dictionaries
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
                        "metadata": {"unique_classes": [str(c) for c in unique_classes]},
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

    def _compute_binary_classification_report(
        self, y_true: List[bool], y_pred: List[bool]
    ) -> ClassificationStats:
        """Compute comprehensive classification report for binary classification.

        Args:
            y_true: List of true values (ground truth)
            y_pred: List of predicted values

        Returns:
            Dictionary containing classification metrics for binary data
        """
        # Convert to numpy arrays for sklearn
        y_true_array = np.array(y_true)
        y_pred_array = np.array(y_pred)

        # Compute confusion matrix
        cm = confusion_matrix(y_true_array, y_pred_array, labels=[False, True])

        # Calculate metrics
        accuracy = accuracy_score(y_true_array, y_pred_array)
        precision = precision_score(y_true_array, y_pred_array, zero_division=0)
        recall = recall_score(y_true_array, y_pred_array, zero_division=0)
        f1 = f1_score(y_true_array, y_pred_array, zero_division=0)

        # Get class-specific metrics
        precision_by_class = {}
        recall_by_class = {}
        f1_by_class = {}
        support_by_class = {}

        for cls in [False, True]:
            cls_str = str(cls)
            y_true_cls = y_true_array == cls
            y_pred_cls = y_pred_array == cls

            # Calculate precision, recall, F1 for this class
            tp = np.sum((y_true_array == cls) & (y_pred_array == cls))
            fp = np.sum((y_true_array != cls) & (y_pred_array == cls))
            fn = np.sum((y_true_array == cls) & (y_pred_array != cls))

            precision_cls = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall_cls = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1_cls = (
                2 * precision_cls * recall_cls / (precision_cls + recall_cls)
                if (precision_cls + recall_cls) > 0
                else 0.0
            )

            # Store in dictionaries
            precision_by_class[cls_str] = float(precision_cls)
            recall_by_class[cls_str] = float(recall_cls)
            f1_by_class[cls_str] = float(f1_cls)
            support_by_class[cls_str] = int(np.sum(y_true_array == cls))

        # Format results as dictionaries
        precision_dict = {
            "macro": float(precision),
            "weighted": float(precision),  # Same as macro for binary
            "by_class": precision_by_class,
        }
        recall_dict = {
            "macro": float(recall),
            "weighted": float(recall),  # Same as macro for binary
            "by_class": recall_by_class,
        }
        f1_dict = {
            "macro": float(f1),
            "weighted": float(f1),  # Same as macro for binary
            "by_class": f1_by_class,
        }
        support_dict = {
            "total": len(y_true),
            "by_class": support_by_class,
        }

        # Final result
        return {
            "accuracy": float(accuracy),
            "precision": precision_dict,
            "recall": recall_dict,
            "f1": f1_dict,
            "support": support_dict,
            "confusion_matrix": cm.tolist(),
            "metadata": {"labels": ["False", "True"]},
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

                    # Get metric type for logging
                    logger.debug(
                        f"Processing ordinal metric: {metric_id}, type: {metric_type.__name__ if hasattr(metric_type, '__name__') else type(metric_type).__name__}"
                    )

                    # Detailed inspection of get_valid_annotation_values
                    valid_values_raw = None
                    if hasattr(metric_type, "get_valid_annotation_values"):
                        try:
                            valid_values_raw = metric_type.get_valid_annotation_values()
                            logger.debug(
                                f"Raw valid annotation values for {metric_id}: {valid_values_raw}"
                            )
                        except Exception as e:
                            logger.error(
                                f"Error getting valid annotation values for {metric_id}: {e}"
                            )

                    # Examine raw enum values in detail
                    for i, (exp, oth) in enumerate(list(zip(expert_values, other_values))[:5]):
                        logger.debug(f"Example pair {i+1} detailed inspection:")

                        # Expert value details
                        logger.debug(f"  Expert value: type={type(exp).__name__}, repr={repr(exp)}")
                        if hasattr(exp, "value"):
                            logger.debug(
                                f"    value: type={type(exp.value).__name__}, repr={repr(exp.value)}, isdigit={exp.value.isdigit() if isinstance(exp.value, str) else False}"
                            )

                        # Other value details
                        logger.debug(f"  Other value: type={type(oth).__name__}, repr={repr(oth)}")
                        if hasattr(oth, "value"):
                            logger.debug(
                                f"    value: type={type(oth.value).__name__}, repr={repr(oth.value)}, isdigit={oth.value.isdigit() if isinstance(oth.value, str) else False}"
                            )

                    # Get valid annotation values that are numeric
                    valid_numeric_values = set()
                    if hasattr(metric_type, "get_valid_annotation_values"):
                        valid_numeric_values = {
                            val
                            for val in metric_type.get_valid_annotation_values()
                            if val.isdigit()
                        }

                    # Log warning if no valid numeric values were found
                    if not valid_numeric_values:
                        logger.warning(
                            f"No valid numeric values found for metric type {metric_type.__name__ if hasattr(metric_type, '__name__') else type(metric_type).__name__} with ID {metric_id}"
                        )
                        logger.debug(
                            f"Valid values that didn't pass isdigit() check: {valid_values_raw}"
                        )
                    else:
                        logger.debug(
                            f"Found {len(valid_numeric_values)} valid numeric values for {metric_type.__name__ if hasattr(metric_type, '__name__') else type(metric_type).__name__}: {valid_numeric_values}"
                        )

                    # Log the actual values in the data before filtering
                    logger.debug(
                        f"Raw expert values (first 10) for {metric_id}: {[str(v) + (f' ({v.value})' if hasattr(v, 'value') else '') for v in list(expert_values)[:10]]}"
                    )
                    logger.debug(
                        f"Raw other values (first 10) for {metric_id}: {[str(v) + (f' ({v.value})' if hasattr(v, 'value') else '') for v in list(other_values)[:10]]}"
                    )

                    # Convert values, filtering to only include valid numeric annotations
                    expert_int = []
                    expert_filtered_count = 0
                    for e in expert_values:
                        # Handle both direct string values and objects with a value attribute
                        if hasattr(e, "value"):
                            value = e.value
                        else:
                            value = str(e)  # Convert to string if it's a direct value

                        if value in valid_numeric_values:
                            expert_int.append(int(value))
                        else:
                            expert_int.append(None)
                            expert_filtered_count += 1
                            logger.debug(
                                f"  - Expert value filtered: {value} (not in {valid_numeric_values})"
                            )

                    other_int = []
                    other_filtered_count = 0
                    for o in other_values:
                        # Handle both direct string values and objects with a value attribute
                        if hasattr(o, "value"):
                            value = o.value
                        else:
                            value = str(o)  # Convert to string if it's a direct value

                        if value in valid_numeric_values:
                            other_int.append(int(value))
                        else:
                            other_int.append(None)
                            other_filtered_count += 1
                            logger.debug(
                                f"  - Other value filtered: {value} (not in {valid_numeric_values})"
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
                        (e, o)
                        for e, o in zip(expert_int, other_int)
                        if e is not None and o is not None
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

                    ordinal_metrics[metric_id][technique_id] = self._compute_classification_stats(
                        list(expert_filtered),
                        list(other_filtered),
                        is_binary=False,
                        metric_type=metric_type,
                        metric_id=metric_id,
                        technique_id=technique_id,
                    )

        return {
            "boolean_metrics": boolean_metrics,
            "ordinal_metrics": ordinal_metrics,
        }
