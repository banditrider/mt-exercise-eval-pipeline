"""Statistics analysis for annotations."""

from collections import defaultdict
from typing import Any, Dict, List, Optional, TypedDict, Union

from src.analysis.base import AnalysisStep
from src.schemas.automated_annotations_schema import Annotations
from src.schemas.metric_config_schema import MetricsConfig
from src.schemas.metrics_schema import (
    METRIC_TYPE_MAPPING,
    BloomLevel,
    DifficultyLevel,
    ExerciseRelevance,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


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
    # New fields for exercise type specific statistics
    numerical_boolean_metrics: Dict[str, Dict[str, BooleanStats]]
    numerical_enum_metrics: Dict[str, Dict[str, MetricStats]]
    radio_boolean_metrics: Dict[str, Dict[str, BooleanStats]]
    radio_enum_metrics: Dict[str, Dict[str, MetricStats]]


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

    def _compute_enum_stats(self, values: List[str], metric_type: Any) -> MetricStats:
        """Compute statistics for enum values.

        Args:
            values: List of enum values
            metric_type: The enum type

        Returns:
            Dictionary containing total count and counts/percentages for each value
        """
        total = len(values)
        counts: Dict[str, int] = defaultdict(int)

        # Count values, handling both enum instances and string values
        for value in values:
            if isinstance(value, bool):
                logger.warning(f"Found boolean value in enum metric: {value}")
                counts["not_set"] += 1
            elif isinstance(value, (BloomLevel, DifficultyLevel, ExerciseRelevance)):
                counts[value.value] += 1
            elif isinstance(value, str):
                if value == "BloomLevel.NOT_SET":
                    counts["not_set"] += 1
                else:
                    counts[value] += 1
            else:
                logger.warning(f"Unexpected value type in enum metric: {type(value)}")
                counts["not_set"] += 1

        # Get all valid values for this metric type and ensure they're all in counts
        if hasattr(metric_type, "get_valid_values"):
            # For statistics, we want ALL possible values
            valid_values = metric_type.get_valid_values()
            for value in valid_values:
                if value not in counts:
                    counts[value] = 0

        # Compute percentages
        percentages = {
            value: (count / total * 100) if total > 0 else 0.0 for value, count in counts.items()
        }

        return {
            "total": total,
            "counts": counts,
            "percentages": percentages,
        }

    def _collect_metric_values_by_exercise_type(
        self, annotations: Annotations
    ) -> Dict[str, Dict[str, Dict[str, List[Any]]]]:
        """Collect metric values grouped by exercise type.

        Returns:
            Dict with keys 'all', 'numerical', 'radio' containing metric values
        """
        # Initialize data structures
        all_values: Dict[str, Dict[str, List[Any]]] = defaultdict(lambda: defaultdict(list))
        numerical_values: Dict[str, Dict[str, List[Any]]] = defaultdict(lambda: defaultdict(list))
        radio_values: Dict[str, Dict[str, List[Any]]] = defaultdict(lambda: defaultdict(list))

        # Collect values by metric, technique, and exercise type
        for exercise_id, exercise in annotations.annotations.items():
            exercise_type = exercise.exercise_answer_type

            for metric_id, techniques in exercise.metrics.items():
                for technique_id, annotation in techniques.items():
                    # Get the raw score value for analysis
                    score = annotation.score

                    # Add to all exercises
                    all_values[metric_id][technique_id].append(score)

                    # Add to type-specific collections
                    if exercise_type == "numerical":
                        numerical_values[metric_id][technique_id].append(score)
                    elif exercise_type == "radio_button":
                        radio_values[metric_id][technique_id].append(score)

        return {"all": all_values, "numerical": numerical_values, "radio": radio_values}

    def _compute_statistics_for_values(
        self, metric_values: Dict[str, Dict[str, List[Any]]]
    ) -> tuple[Dict[str, Dict[str, BooleanStats]], Dict[str, Dict[str, MetricStats]]]:
        """Compute statistics for a collection of metric values.

        Returns:
            Tuple of (boolean_metrics, enum_metrics)
        """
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
                    technique_id: self._compute_enum_stats(values, metric_type)
                    for technique_id, values in technique_values.items()
                }

        return boolean_metrics, enum_metrics

    def _verify_metric_totals(
        self, stats_result: StatisticsResult, annotations: Annotations
    ) -> None:
        """Verify that metric totals match expected values.

        Args:
            stats_result: The computed statistics result
            annotations: The original annotations for exercise type counting
        """
        # Load metrics configuration
        metrics_config = MetricsConfig.load("metrics_002")

        # Count exercises by type
        numerical_count = sum(
            1 for ann in annotations.annotations.values() if ann.exercise_answer_type == "numerical"
        )
        radio_count = sum(
            1
            for ann in annotations.annotations.values()
            if ann.exercise_answer_type == "radio_button"
        )
        total_count = len(annotations.annotations)

        # Expected totals from descriptive.py
        expected_numerical = 263
        expected_radio = 280
        expected_total = 543

        # Verify exercise counts
        if numerical_count != expected_numerical:
            logger.warning(
                f"Numerical exercise count mismatch: found {numerical_count}, expected {expected_numerical}"
            )
        if radio_count != expected_radio:
            logger.warning(
                f"Radio exercise count mismatch: found {radio_count}, expected {expected_radio}"
            )
        if total_count != expected_total:
            logger.warning(
                f"Total exercise count mismatch: found {total_count}, expected {expected_total}"
            )

        # Get the true count of llm_solution_generated for expert/kortemeyer
        llm_solution_generated_true_count = 0
        if "llm_solution_generated" in stats_result["boolean_metrics"]:
            if "expert/kortemeyer" in stats_result["boolean_metrics"]["llm_solution_generated"]:
                llm_solution_generated_true_count = stats_result["boolean_metrics"][
                    "llm_solution_generated"
                ]["expert/kortemeyer"]["true_count"]

        # Verify metric totals for expert/kortemeyer technique
        all_correct = True

        # Collect all metrics from both boolean and enum results
        all_metrics = set()
        for metric_id in stats_result["boolean_metrics"]:
            if "expert/kortemeyer" in stats_result["boolean_metrics"][metric_id]:
                all_metrics.add(metric_id.replace("_", "-"))
        for metric_id in stats_result["enum_metrics"]:
            if "expert/kortemeyer" in stats_result["enum_metrics"][metric_id]:
                all_metrics.add(metric_id.replace("_", "-"))

        # Check numerical metrics
        numerical_metrics = metrics_config.numerical_only_metrics
        for metric_id in numerical_metrics:
            metric_id_underscored = metric_id.replace("-", "_")
            total = 0

            # Check in boolean metrics
            if metric_id_underscored in stats_result["boolean_metrics"]:
                if "expert/kortemeyer" in stats_result["boolean_metrics"][metric_id_underscored]:
                    total = stats_result["boolean_metrics"][metric_id_underscored][
                        "expert/kortemeyer"
                    ]["total"]
            # Check in enum metrics
            elif metric_id_underscored in stats_result["enum_metrics"]:
                if "expert/kortemeyer" in stats_result["enum_metrics"][metric_id_underscored]:
                    total = stats_result["enum_metrics"][metric_id_underscored][
                        "expert/kortemeyer"
                    ]["total"]

            if total > 0 and total != expected_numerical:
                logger.warning(
                    f"Numerical metric '{metric_id}' total mismatch: found {total}, expected {expected_numerical}"
                )
                all_correct = False

        # Check radio-only metrics
        radio_metrics = metrics_config.radio_only_metrics
        for metric_id in radio_metrics:
            metric_id_underscored = metric_id.replace("-", "_")
            total = 0

            # Check in boolean metrics
            if metric_id_underscored in stats_result["boolean_metrics"]:
                if "expert/kortemeyer" in stats_result["boolean_metrics"][metric_id_underscored]:
                    total = stats_result["boolean_metrics"][metric_id_underscored][
                        "expert/kortemeyer"
                    ]["total"]
            # Check in enum metrics
            elif metric_id_underscored in stats_result["enum_metrics"]:
                if "expert/kortemeyer" in stats_result["enum_metrics"][metric_id_underscored]:
                    total = stats_result["enum_metrics"][metric_id_underscored][
                        "expert/kortemeyer"
                    ]["total"]

            if total > 0 and total != expected_radio:
                logger.warning(
                    f"Radio metric '{metric_id}' total mismatch: found {total}, expected {expected_radio}"
                )
                all_correct = False

        # Check mutual metrics
        mutual_metrics = metrics_config.mutual_metrics
        for metric_id in mutual_metrics:
            metric_id_underscored = metric_id.replace("-", "_")
            total = 0

            # Check in boolean metrics
            if metric_id_underscored in stats_result["boolean_metrics"]:
                if "expert/kortemeyer" in stats_result["boolean_metrics"][metric_id_underscored]:
                    total = stats_result["boolean_metrics"][metric_id_underscored][
                        "expert/kortemeyer"
                    ]["total"]
            # Check in enum metrics
            elif metric_id_underscored in stats_result["enum_metrics"]:
                if "expert/kortemeyer" in stats_result["enum_metrics"][metric_id_underscored]:
                    total = stats_result["enum_metrics"][metric_id_underscored][
                        "expert/kortemeyer"
                    ]["total"]

            # Special case for llm-solution-is-correct: should match llm_solution_generated true count
            if metric_id == "llm-solution-is-correct":
                if total > 0 and total != llm_solution_generated_true_count:
                    logger.warning(
                        f"Metric '{metric_id}' total mismatch: found {total}, expected {llm_solution_generated_true_count} (based on llm_solution_generated=true count)"
                    )
                    all_correct = False
            elif total > 0 and total != expected_total:
                logger.warning(
                    f"Mutual metric '{metric_id}' total mismatch: found {total}, expected {expected_total}"
                )
                all_correct = False

        if all_correct:
            logger.info("All metric totals verification passed:")
            logger.info(f"- Numerical metrics: {expected_numerical}")
            logger.info(f"- Radio-button metrics: {expected_radio}")
            logger.info(f"- Mutual metrics: {expected_total}")
            logger.info(
                f"- llm-solution-is-correct: {llm_solution_generated_true_count} (based on llm_solution_generated=true)"
            )

    def analyze(self, annotations: Annotations) -> StatisticsResult:
        """Analyze annotation statistics for each metric.

        Args:
            annotations: The annotations to analyze

        Returns:
            Dictionary containing statistics for boolean and enum metrics,
            including separate statistics for numerical and radio exercises
        """
        # Collect values grouped by exercise type
        values_by_type = self._collect_metric_values_by_exercise_type(annotations)

        # Compute statistics for all exercises
        boolean_metrics, enum_metrics = self._compute_statistics_for_values(values_by_type["all"])

        # Compute statistics for numerical exercises only
        numerical_boolean_metrics, numerical_enum_metrics = self._compute_statistics_for_values(
            values_by_type["numerical"]
        )

        # Compute statistics for radio exercises only
        radio_boolean_metrics, radio_enum_metrics = self._compute_statistics_for_values(
            values_by_type["radio"]
        )

        result = {
            "boolean_metrics": boolean_metrics,
            "enum_metrics": enum_metrics,
            "numerical_boolean_metrics": numerical_boolean_metrics,
            "numerical_enum_metrics": numerical_enum_metrics,
            "radio_boolean_metrics": radio_boolean_metrics,
            "radio_enum_metrics": radio_enum_metrics,
        }

        # Verify totals
        self._verify_metric_totals(result, annotations)

        return result
