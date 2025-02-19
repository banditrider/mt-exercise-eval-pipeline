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


class BooleanCorrelation(TypedDict):
    """Results of boolean correlation analysis."""

    agreement: float
    phi: float
    kappa: float


class OrdinalCorrelation(TypedDict):
    """Results of ordinal correlation analysis."""

    agreement: float
    spearman: float
    kendall: float
    weighted_kappa: float
    pearson_r: float
    r_squared: float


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
        """
        if not expert_values or not other_values:
            return {"agreement": 0.0, "phi": 0.0, "kappa": 0.0}

        # Convert to numpy arrays for easier computation
        expert_arr = np.array(expert_values, dtype=bool)
        other_arr = np.array(other_values, dtype=bool)

        # Calculate agreement
        agreement = np.mean(expert_arr == other_arr) * 100

        # Calculate phi coefficient
        confusion_matrix = stats.contingency.crosstab(expert_arr, other_arr)[1]
        try:
            phi = stats.contingency.association(confusion_matrix, method="pearson")
        except ValueError:
            phi = 0.0

        # Calculate Cohen's kappa
        try:
            kappa = cohen_kappa_score(expert_arr, other_arr)
        except ValueError:
            kappa = 0.0

        return {"agreement": agreement, "phi": phi, "kappa": kappa}

    def _compute_ordinal_correlation(
        self, expert_values: List[str], other_values: List[str], enum_type: type
    ) -> OrdinalCorrelation:
        """Compute correlation metrics for ordinal (enum) values.

        Args:
            expert_values: List of expert's enum values
            other_values: List of non-expert's enum values
            enum_type: The enum type (BloomLevel, DifficultyLevel, or ExerciseRelevance)

        Returns:
            Dictionary containing:
            - agreement: Exact agreement percentage
            - spearman: Spearman rank correlation
            - kendall: Kendall's tau correlation
            - weighted_kappa: Cohen's weighted kappa
            - pearson_r: Pearson correlation coefficient
            - r_squared: Coefficient of determination (r²)
        """
        if not expert_values or not other_values:
            return {
                "agreement": 0.0,
                "spearman": 0.0,
                "kendall": 0.0,
                "weighted_kappa": 0.0,
                "pearson_r": 0.0,
                "r_squared": 0.0,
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
            }

        expert_valid, other_valid = zip(*valid_pairs)

        # Calculate exact agreement
        agreement = np.mean(np.array(expert_values) == np.array(other_values)) * 100

        # Calculate Spearman correlation
        try:
            spearman = stats.spearmanr(expert_valid, other_valid)[0]
        except ValueError:
            spearman = 0.0

        # Calculate Kendall's tau
        try:
            kendall = stats.kendalltau(expert_valid, other_valid)[0]
        except ValueError:
            kendall = 0.0

        # Calculate weighted kappa
        try:
            # Create weights matrix for ordinal categories
            categories = len(set(expert_valid))
            weights = 1 - np.abs(np.subtract.outer(range(categories), range(categories))) / (
                categories - 1
            )
            weighted_kappa = cohen_kappa_score(expert_valid, other_valid, weights=weights)
        except ValueError:
            weighted_kappa = 0.0

        # Calculate Pearson's r and r²
        try:
            pearson_r = stats.pearsonr(expert_valid, other_valid)[0]
            r_squared = pearson_r**2
        except ValueError:
            pearson_r = 0.0
            r_squared = 0.0

        return {
            "agreement": agreement,
            "spearman": spearman,
            "kendall": kendall,
            "weighted_kappa": weighted_kappa,
            "pearson_r": pearson_r,
            "r_squared": r_squared,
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
                        [v.value for v in expert_values],
                        [v.value for v in other_values],
                        metric_type,
                    )

        return {
            "boolean_metrics": boolean_metrics,
            "ordinal_metrics": ordinal_metrics,
        }
