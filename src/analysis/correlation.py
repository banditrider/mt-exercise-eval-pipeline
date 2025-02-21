"""Correlation analysis for annotations."""

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, TypedDict, Union, cast

import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score

from src.analysis.base import AnalysisStep
from src.config import config
from src.schemas.automated_annotations_schema import Annotations
from src.schemas.metrics_schema import (
    METRIC_TYPE_MAPPING,
    BloomLevel,
    DifficultyLevel,
    ExerciseRelevance,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class BooleanCorrelation(TypedDict):
    """Results of boolean correlation analysis."""

    agreement: float
    phi: float
    kappa: float
    metadata: Dict[str, str]


class OrdinalCorrelation(TypedDict):
    """Results of ordinal correlation analysis."""

    # Basic agreement metrics
    agreement: float  # Exact match percentage
    weighted_kappa: float  # Cohen's Kappa with quadratic weights

    # Correlation coefficients
    spearman: float  # Spearman's rank correlation
    kendall: float  # Kendall's tau
    pearson: float  # Pearson's correlation

    # Error metrics
    mae: float  # Mean Absolute Error
    rmse: float  # Root Mean Square Error

    # Confidence intervals (95%)
    spearman_ci: tuple[float, float]  # Confidence interval for Spearman's correlation

    # Additional information
    metadata: Dict[str, str]


class CorrelationResult(TypedDict):
    """Results of correlation analysis for all metrics."""

    boolean_metrics: Dict[str, Dict[str, BooleanCorrelation]]
    ordinal_metrics: Dict[str, Dict[str, OrdinalCorrelation]]


class CorrelationAnalysis(AnalysisStep[CorrelationResult]):
    """Compute correlations between expert and non-expert annotations."""

    def __init__(self):
        """Initialize the correlation analysis."""
        self.expert_id = config.evaluation.analysis.steps.correlation.expert_technique_id

    def _compute_boolean_correlation(
        self, expert_values: List[bool], other_values: List[bool]
    ) -> BooleanCorrelation:
        """Compute correlation metrics for boolean values.

        Args:
            expert_values: List of expert's boolean values
            other_values: List of non-expert's boolean values

        Returns:
            Dictionary containing:
            - agreement: Percentage agreement
            - phi: Phi coefficient (correlation for binary variables)
            - kappa: Cohen's kappa
            - metadata: Information about edge cases and warnings
        """
        metadata: Dict[str, str] = {}

        if not expert_values or not other_values:
            return {
                "agreement": 0.0,
                "phi": 0.0,
                "kappa": 0.0,
                "metadata": {"warning": "No values available for correlation"},
            }

        # Convert to numpy arrays for easier computation
        expert_arr = np.array(expert_values, dtype=bool)
        other_arr = np.array(other_values, dtype=bool)

        # Calculate agreement
        agreement = np.mean(expert_arr == other_arr) * 100

        # Check for single label case
        unique_expert = len(np.unique(expert_arr))
        unique_other = len(np.unique(other_arr))
        if unique_expert == 1 or unique_other == 1:
            metadata["warning"] = "Single label found in correlation computation"
            logger.info(
                f"Single label case detected: expert unique={unique_expert}, other unique={unique_other}"
            )

        # Calculate phi coefficient
        confusion_matrix = stats.contingency.crosstab(expert_arr, other_arr)[1]
        try:
            phi = stats.contingency.association(confusion_matrix, method="pearson")
        except ValueError as e:
            phi = 0.0
            metadata["phi_error"] = str(e)
            logger.info(f"Could not compute phi coefficient: {e}")

        # Calculate Cohen's kappa
        try:
            kappa = cohen_kappa_score(expert_arr, other_arr)
        except ValueError as e:
            kappa = 0.0
            metadata["kappa_error"] = str(e)
            logger.info(f"Could not compute kappa: {e}")

        return {"agreement": agreement, "phi": phi, "kappa": kappa, "metadata": metadata}

    def _compute_ordinal_correlation(
        self, expert_values: List[Any], other_values: List[Any], metric_type: Any
    ) -> OrdinalCorrelation:
        """Compute correlation for ordinal values.

        Args:
            expert_values: List of expert values
            other_values: List of other values
            metric_type: The enum type

        Returns:
            Dictionary containing correlation metrics
        """

        # Convert enum instances to their numeric values for correlation
        def to_numeric(values: List[Any], metric_type: Any) -> List[Optional[int]]:
            """Convert enum instances to their numeric values for correlation.

            Args:
                values: List of values to convert
                metric_type: The enum type

            Returns:
                List of numeric values, with None for invalid/special values
            """
            numeric_values: List[Optional[int]] = []
            for v in values:
                if isinstance(v, (BloomLevel, DifficultyLevel, ExerciseRelevance)):
                    # Skip special values
                    if v.value in {"not_set", "nA"}:
                        numeric_values.append(None)
                        continue
                    numeric_values.append(int(v.value))
                elif isinstance(v, str):
                    # Skip special string values
                    if v in {"not_set", "nA", "BloomLevel.NOT_SET"}:
                        numeric_values.append(None)
                        continue
                    try:
                        numeric_values.append(int(v))
                    except ValueError:
                        numeric_values.append(None)
                else:
                    numeric_values.append(None)
            return numeric_values

        # Convert to numeric values
        expert_numeric = to_numeric(expert_values, metric_type)
        other_numeric = to_numeric(other_values, metric_type)

        # Filter out None values
        valid_pairs = [
            (e, o) for e, o in zip(expert_numeric, other_numeric) if e is not None and o is not None
        ]

        if not valid_pairs:
            return {
                "agreement": 0.0,
                "weighted_kappa": 0.0,
                "spearman": 0.0,
                "kendall": 0.0,
                "pearson": 0.0,
                "mae": float("inf"),
                "rmse": float("inf"),
                "spearman_ci": (0.0, 0.0),
                "metadata": {
                    "total_pairs": str(len(expert_values)),
                    "valid_pairs": "0",
                    "warning": "No valid numeric pairs found",
                },
            }

        expert_valid, other_valid = zip(*valid_pairs)
        expert_array = np.array(expert_valid)
        other_array = np.array(other_valid)

        try:
            # Basic agreement
            agreement = np.mean(expert_array == other_array) * 100

            # Check for single value case
            unique_expert = len(set(expert_valid))
            unique_other = len(set(other_valid))
            is_single_value = (
                unique_expert == 1 and unique_other == 1 and expert_valid[0] == other_valid[0]
            )

            # Compute weighted kappa with quadratic weights
            try:
                weighted_kappa = cohen_kappa_score(expert_valid, other_valid, weights="quadratic")
            except Exception as e:
                logger.debug(f"Could not compute weighted kappa: {e}")
                weighted_kappa = 1.0 if is_single_value else 0.0

            # Correlation coefficients
            if is_single_value:
                # Perfect agreement case
                spearman, spearman_p = 1.0, 1.0
                kendall, kendall_p = 1.0, 1.0
                pearson, pearson_p = 1.0, 1.0
                spearman_ci = (1.0, 1.0)
                mae = 0.0
                rmse = 0.0
            else:
                # Normal case with variation
                spearman, spearman_p = stats.spearmanr(expert_valid, other_valid)
                kendall, kendall_p = stats.kendalltau(expert_valid, other_valid)
                pearson, pearson_p = stats.pearsonr(expert_valid, other_valid)

                # Error metrics
                mae = np.mean(np.abs(expert_array - other_array))
                rmse = np.sqrt(np.mean((expert_array - other_array) ** 2))

                # Compute confidence interval for Spearman correlation using Fisher's Z transform
                n = len(valid_pairs)
                z = np.arctanh(spearman)
                se = 1 / np.sqrt(n - 3)
                z_ci = stats.norm.interval(0.95, loc=z, scale=se)
                spearman_ci = tuple(np.tanh(z_ci))  # type: ignore

            metadata = {
                "total_pairs": str(len(expert_values)),
                "valid_pairs": str(len(valid_pairs)),
                "spearman_p": f"{spearman_p:.4f}",
                "kendall_p": f"{kendall_p:.4f}",
                "pearson_p": f"{pearson_p:.4f}",
            }

            if is_single_value:
                metadata["note"] = f"Perfect agreement on single value: {expert_valid[0]}"

            return {
                "agreement": float(agreement),
                "weighted_kappa": float(weighted_kappa),
                "spearman": float(spearman),
                "kendall": float(kendall),
                "pearson": float(pearson),
                "mae": float(mae),
                "rmse": float(rmse),
                "spearman_ci": spearman_ci,
                "metadata": metadata,
            }

        except Exception as e:
            logger.warning(f"Error computing correlations: {e}")
            return {
                "agreement": 0.0,
                "weighted_kappa": 0.0,
                "spearman": 0.0,
                "kendall": 0.0,
                "pearson": 0.0,
                "mae": float("inf"),
                "rmse": float("inf"),
                "spearman_ci": (0.0, 0.0),
                "metadata": {
                    "total_pairs": str(len(expert_values)),
                    "valid_pairs": str(len(valid_pairs)),
                    "warning": f"Error computing correlations: {str(e)}",
                },
            }

    def analyze(self, annotations: Annotations) -> CorrelationResult:
        """Analyze correlations between expert and non-expert annotations.

        Args:
            annotations: The annotations to analyze

        Returns:
            Dictionary containing correlation results for boolean and ordinal metrics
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

        # Compute correlations for each metric
        boolean_metrics: Dict[str, Dict[str, BooleanCorrelation]] = {}
        ordinal_metrics: Dict[str, Dict[str, OrdinalCorrelation]] = {}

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
                    boolean_metrics[metric_id][technique_id] = self._compute_boolean_correlation(
                        list(cast(Tuple[bool, ...], expert_values)),
                        list(cast(Tuple[bool, ...], other_values)),
                    )
            elif metric_type in (BloomLevel, DifficultyLevel, ExerciseRelevance):
                ordinal_metrics[metric_id] = {}
                for technique_id, pairs in technique_pairs.items():
                    if not pairs:
                        continue
                    expert_values, other_values = zip(*pairs)
                    ordinal_metrics[metric_id][technique_id] = self._compute_ordinal_correlation(
                        list(expert_values),
                        list(other_values),
                        metric_type,
                    )

        return {
            "boolean_metrics": boolean_metrics,
            "ordinal_metrics": ordinal_metrics,
        }
