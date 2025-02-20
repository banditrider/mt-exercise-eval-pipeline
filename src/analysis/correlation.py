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

    agreement: float
    spearman: float
    kendall: float
    weighted_kappa: float
    pearson_r: float
    r_squared: float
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
        self, expert_values: List[str], other_values: List[str], enum_type: type
    ) -> OrdinalCorrelation:
        """Compute correlation metrics for ordinal (enum) values.

        Args:
            expert_values: List of expert's enum values
            other_values: List of non-expert's enum values
            enum_type: The enum type (BloomLevel, DifficultyLevel, or ExerciseRelevance)

        Returns:
            Dictionary containing correlation metrics and metadata about edge cases
        """
        metadata: Dict[str, str] = {}

        if not expert_values or not other_values:
            return {
                "agreement": 0.0,
                "spearman": 0.0,
                "kendall": 0.0,
                "weighted_kappa": 0.0,
                "pearson_r": 0.0,
                "r_squared": 0.0,
                "metadata": {"warning": "No values available for correlation"},
            }

        # Convert enum values to numeric
        def to_numeric(values: List[str]) -> List[float]:
            return [float(v) if v not in ("nA", "not_set") else np.nan for v in values]

        expert_numeric = to_numeric(expert_values)
        other_numeric = to_numeric(other_values)

        # Remove pairs with NaN values
        valid_pairs = [
            (e, o)
            for e, o in zip(expert_numeric, other_numeric)
            if not (np.isnan(e) or np.isnan(o))
        ]

        if not valid_pairs:
            return {
                "agreement": 0.0,
                "spearman": 0.0,
                "kendall": 0.0,
                "weighted_kappa": 0.0,
                "pearson_r": 0.0,
                "r_squared": 0.0,
                "metadata": {"warning": "No valid pairs after removing NaN values"},
            }

        expert_valid, other_valid = zip(*valid_pairs)

        # Check for single value case
        unique_expert = len(set(expert_valid))
        unique_other = len(set(other_valid))
        if unique_expert == 1 or unique_other == 1:
            metadata["warning"] = "Single value found in correlation computation"
            logger.info(
                f"Single value case detected: expert unique={unique_expert}, other unique={unique_other}"
            )

        # Calculate exact agreement
        agreement = np.mean(np.array(expert_values) == np.array(other_values)) * 100

        # Calculate Spearman correlation
        try:
            spearman = stats.spearmanr(expert_valid, other_valid)[0]
        except ValueError as e:
            spearman = 0.0
            metadata["spearman_error"] = str(e)
            logger.info(f"Could not compute Spearman correlation: {e}")

        # Calculate Kendall's tau
        try:
            kendall = stats.kendalltau(expert_valid, other_valid)[0]
        except ValueError as e:
            kendall = 0.0
            metadata["kendall_error"] = str(e)
            logger.info(f"Could not compute Kendall's tau: {e}")

        # Calculate weighted kappa
        try:
            # Create weights matrix for ordinal categories
            categories = len(set(expert_valid))
            weights = 1 - np.abs(np.subtract.outer(range(categories), range(categories))) / (
                categories - 1
            )
            weighted_kappa = cohen_kappa_score(expert_valid, other_valid, weights=weights)
        except (ValueError, ZeroDivisionError) as e:
            weighted_kappa = 0.0
            metadata["weighted_kappa_error"] = str(e)
            logger.info(f"Could not compute weighted kappa: {e}")

        # Calculate Pearson's r and r²
        try:
            pearson_r = stats.pearsonr(expert_valid, other_valid)[0]
            r_squared = pearson_r**2
        except ValueError as e:
            pearson_r = 0.0
            r_squared = 0.0
            metadata["pearson_error"] = str(e)
            logger.info(f"Could not compute Pearson correlation: {e}")

        return {
            "agreement": agreement,
            "spearman": spearman,
            "kendall": kendall,
            "weighted_kappa": weighted_kappa,
            "pearson_r": pearson_r,
            "r_squared": r_squared,
            "metadata": metadata,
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
                    # Skip if any value is a boolean (shouldn't happen, but just in case)
                    if any(isinstance(v, bool) for v in expert_values) or any(
                        isinstance(v, bool) for v in other_values
                    ):
                        logger.warning(
                            f"Skipping ordinal correlation for {metric_id} as it contains boolean values"
                        )
                        continue
                    ordinal_metrics[metric_id][technique_id] = self._compute_ordinal_correlation(
                        [v.value if hasattr(v, "value") else str(v) for v in expert_values],
                        [v.value if hasattr(v, "value") else str(v) for v in other_values],
                        metric_type,
                    )

        return {
            "boolean_metrics": boolean_metrics,
            "ordinal_metrics": ordinal_metrics,
        }
