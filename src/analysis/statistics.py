"""Statistics analysis for annotations."""

from collections import defaultdict
from typing import Any, Dict, List, Optional, TypedDict, Union

from src.analysis.base import AnalysisStep
from src.schemas.automated_annotations_schema import Annotations
from src.schemas.metrics_schema import (
    METRIC_TYPE_MAPPING,
    BloomLevel,
    DifficultyLevel,
    ExerciseRelevance,
)


class BooleanStats(TypedDict):
    total: int
    true_count: int
    false_count: int
    true_percentage: float


class MetricStats(TypedDict):
    total: int
    counts: Dict[str, int]
    percentages: Dict[str, float]


class StatisticsResult(TypedDict):
    boolean_metrics: Dict[str, Dict[str, BooleanStats]]
    enum_metrics: Dict[str, Dict[str, MetricStats]]


class EnumStats(TypedDict):
    total: int
    counts: Dict[str, int]
    percentages: Dict[str, float]


class StatisticsAnalysis(AnalysisStep[StatisticsResult]):
    """Compute statistics for each metric across all exercises."""

    def _compute_boolean_stats(self, values: List[bool]) -> BooleanStats:
        """Compute statistics for boolean values.

        Args:
            values: List of boolean values

        Returns:
            Dictionary containing:
            - total: Total number of values
            - true_count: Number of True values
            - false_count: Number of False values
            - true_percentage: Percentage of True values
        """
        if not values:
            return {
                "total": 0,
                "true_count": 0,
                "false_count": 0,
                "true_percentage": 0.0,
            }

        true_count = sum(1 for v in values if v)
        total = len(values)
        return {
            "total": total,
            "true_count": true_count,
            "false_count": total - true_count,
            "true_percentage": (true_count / total) * 100 if total > 0 else 0.0,
        }

    def _compute_enum_stats(self, values: List[str], enum_type: type) -> EnumStats:
        """Compute statistics for enum values.

        Args:
            values: List of enum values
            enum_type: The enum type (BloomLevel, DifficultyLevel, or ExerciseRelevance)

        Returns:
            Dictionary containing:
            - total: Total number of values
            - counts: Dictionary mapping enum values to their counts
            - percentages: Dictionary mapping enum values to their percentages
        """
        if not values:
            return {"total": 0, "counts": {}, "percentages": {}}

        counts: Dict[str, int] = defaultdict(int)
        for value in values:
            counts[value] += 1

        total = len(values)
        percentages = {value: (count / total) * 100 for value, count in counts.items()}

        return {"total": total, "counts": dict(counts), "percentages": percentages}

    def analyze(self, annotations: Annotations) -> StatisticsResult:
        """Analyze annotation statistics for each metric.

        Args:
            annotations: The annotations to analyze

        Returns:
            Dictionary containing statistics for boolean and enum metrics
        """
        # Initialize data structures to collect values by metric
        metric_values: Dict[str, Dict[str, List[Any]]] = defaultdict(lambda: defaultdict(list))

        # Collect values by metric and technique
        for exercise in annotations.annotations.values():
            for metric_id, techniques in exercise.metrics.items():
                for technique_id, annotation in techniques.items():
                    metric_values[metric_id][technique_id].append(annotation.score)

        # Compute statistics for each metric
        boolean_metrics: Dict[str, Dict[str, BooleanStats]] = {}
        enum_metrics: Dict[str, Dict[str, MetricStats]] = {}

        for metric_id, technique_values in metric_values.items():
            metric_type = METRIC_TYPE_MAPPING.get(metric_id)
            if not metric_type:
                continue

            if metric_type == bool:
                boolean_metrics[metric_id] = {
                    technique_id: self._compute_boolean_stats(values)
                    for technique_id, values in technique_values.items()
                }
            elif metric_type in (BloomLevel, DifficultyLevel, ExerciseRelevance):
                enum_metrics[metric_id] = {
                    technique_id: self._compute_enum_stats([v.value for v in values], metric_type)
                    for technique_id, values in technique_values.items()
                }

        return {"boolean_metrics": boolean_metrics, "enum_metrics": enum_metrics}
