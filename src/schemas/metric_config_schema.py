"""Schema definitions for metric configurations."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from pydantic import BaseModel, Field

from src.utils.logger import get_logger
from src.utils.paths import get_metric_file_path

logger = get_logger(__name__)


class MetricOption(BaseModel):
    """Model for metric options in select-type metrics."""

    id: str = Field(..., description="Identifier for the option")
    label: str = Field(..., description="Display label for the option")


class MetricDefinition(BaseModel):
    """Model for individual metric definitions."""

    metric_id: str = Field(..., description="Unique identifier for the metric")
    human_metric: str = Field(..., description="Human-readable name for the metric")
    definition: str = Field(..., description="Detailed description of what the metric measures")
    rating: str = Field(..., description="Rating guidelines and possible values")
    radio_only: bool = Field(
        ..., description="Whether this metric only applies to radio button exercises"
    )
    numerical_only: bool = Field(
        ..., description="Whether this metric only applies to numerical exercises"
    )
    short_title: str = Field(..., description="Concise title for the metric")
    category: str = Field(..., description="Category under which the metric is classified")
    control_type: str = Field(..., description="UI control type (checkbox, select, etc.)")
    editable: bool = Field(..., description="Whether the metric can be edited")
    visible: bool = Field(..., description="Whether the metric is visible in the UI")
    is_helper_metric: bool = Field(
        None,
        description="Whether the metric is a helper metric - will be excluded from the metric sets.",
    )
    rating_mapping: Optional[Dict[str, str]] = Field(
        None, description="Optional mapping of rating values to descriptions"
    )
    rating_clarifications_and_guidelines: Optional[str] = Field(
        None, description="Additional guidelines for rating"
    )
    examples: Optional[str] = Field(None, description="Example cases with expected ratings")
    dataset_properties_used: List[str] = Field(
        ..., description="Dataset properties used by this metric"
    )
    options: Optional[List[MetricOption]] = Field(
        None, description="Options for select-type metrics"
    )
    editability_depends_on: Optional[str] = Field(
        None, description="Metric ID that controls editability"
    )


class MetricsConfig(BaseModel):
    """Root model for metrics configuration files."""

    version: str = Field(..., description="Version identifier of the metrics file")
    metrics: List[MetricDefinition] = Field(..., description="List of metric definitions")

    def __init__(self, **data):
        super().__init__(**data)
        # Sort metrics by metric_id when initialized
        self.metrics.sort(key=lambda x: x.metric_id)

    @property
    def helper_metrics(self) -> set[str]:
        """Get set of metric IDs where editable is false."""
        return {metric.metric_id for metric in self.metrics if metric.is_helper_metric}

    @property
    def _radio_only_metrics(self) -> set[str]:
        """Get set of metric IDs that are radio_only."""
        return {metric.metric_id for metric in self.metrics if metric.radio_only}

    @property
    def _numerical_only_metrics(self) -> set[str]:
        """Get set of metric IDs that are numerical_only."""
        return {metric.metric_id for metric in self.metrics if metric.numerical_only}

    @property
    def _neither_radio_nor_numerical_metrics(self) -> set[str]:
        """Get set of metric IDs that are neither radio_only nor numerical_only."""
        return {
            metric.metric_id
            for metric in self.metrics
            if not metric.radio_only and not metric.numerical_only
        }

    @property
    def radio_metrics(self) -> set[str]:
        """Get set of metric IDs that are either radio_only or have both radio_only and numerical_only as false, excluding helper metrics."""
        return (
            self._radio_only_metrics | self._neither_radio_nor_numerical_metrics
        ) - self.helper_metrics

    @property
    def numerical_metrics(self) -> set[str]:
        """Get set of metric IDs that are either numerical_only or have both radio_only and numerical_only as false, excluding helper metrics."""
        return (
            self._numerical_only_metrics | self._neither_radio_nor_numerical_metrics
        ) - self.helper_metrics

    @property
    def all_metrics(self) -> set[str]:
        """Get union of radio_metrics and numerical_metrics. This excludes helper metrics."""
        return self.radio_metrics | self.numerical_metrics

    @property
    def mutual_metrics(self) -> set[str]:
        """Get intersection of radio_metrics and numerical_metrics (metrics that apply to both types)."""
        return self.radio_metrics & self.numerical_metrics

    @property
    def radio_only_metrics(self) -> set[str]:
        """Get metrics that are only for radio button exercises (not in numerical_metrics)."""
        return self.radio_metrics - self.numerical_metrics

    @property
    def numerical_only_metrics(self) -> set[str]:
        """Get metrics that are only for numerical exercises (not in radio_metrics)."""
        return self.numerical_metrics - self.radio_metrics

    @property
    def bool_metrics(self) -> set[str]:
        """Get set of metric IDs that map to boolean type, excluding helper metrics."""
        from src.schemas.metrics_schema import METRIC_TYPE_MAPPING

        bool_metrics = {
            metric.metric_id for metric in self.metrics if metric.control_type == "checkbox"
        }
        return bool_metrics - self.helper_metrics

    @property
    def categorical_metrics(self) -> set[str]:
        """Get set of metric IDs that map to enum types (BloomLevel, DifficultyLevel, ExerciseRelevance), excluding helper metrics."""
        from src.schemas.metrics_schema import METRIC_TYPE_MAPPING, MetricEnum

        categorical_metrics = {
            metric.metric_id
            for metric in self.metrics
            if metric.control_type in ["dropdown", "radio", "select"]
        }
        return categorical_metrics - self.helper_metrics

    @classmethod
    def load(cls, metrics_file_name: str) -> "MetricsConfig":
        """Load metrics configuration from file.

        Args:
            metrics_file_name: Name of the metrics file (e.g., 'metrics_002')

        Returns:
            Loaded metrics configuration

        Raises:
            FileNotFoundError: If the metrics file doesn't exist
            ValueError: If the metrics file is invalid
        """
        try:
            metrics_path = get_metric_file_path(metrics_file_name)
            logger.debug(f"Loading metrics config from: {metrics_path}")

            with open(metrics_path, "r") as f:
                data = json.load(f)
                return cls.model_validate(data)

        except FileNotFoundError:
            raise FileNotFoundError(f"Metrics file not found: {metrics_file_name}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in metrics file {metrics_file_name}: {e}")
        except Exception as e:
            raise ValueError(f"Error loading metrics file {metrics_file_name}: {e}")

    def get_metric(self, metric_id: str) -> Optional[MetricDefinition]:
        """Get a specific metric definition.

        Args:
            metric_id: ID of the metric to get

        Returns:
            The metric definition if found, None otherwise
        """
        # Replace underscores with hyphens in the metric_id
        normalized_metric_id = metric_id.replace("_", "-")

        # First try to find the metric with the normalized ID
        for metric in self.metrics:
            if metric.metric_id == normalized_metric_id:
                return metric

        # If not found with normalized ID, try the original ID
        for metric in self.metrics:
            if metric.metric_id == metric_id:
                return metric
        return None

    def get_available_metrics(self) -> Set[str]:
        """Get set of all available metric IDs. This includes helper metrics.

        Returns:
            Set of metric IDs
        """
        return {metric.metric_id for metric in self.metrics}

    def validate_metric_ids(self, metric_ids: List[str]) -> List[str]:
        """Validate a list of metric IDs against available metrics.

        Args:
            metric_ids: List of metric IDs to validate

        Returns:
            List of invalid metric IDs (empty if all are valid)
        """
        available = self.get_available_metrics()
        return [metric_id for metric_id in metric_ids if metric_id not in available]

    def get_metric_answer_types(self, metric_id: str) -> List[str]:
        """
        Get applicable answer types for the given metric based on its configuration.

        Args:
            metric_id: The identifier for the metric.

        Returns:
            A list of answer types that this metric applies to:
             - If radio_only == True and numerical_only == False -> ["radio_button"]
             - If radio_only == False and numerical_only == True -> ["numerical"]
             - If both flags are either True or False -> ["numerical", "radio_button"]

        Raises:
            ValueError: If the specified metric cannot be found in the configuration.
        """
        metric = self.get_metric(metric_id)
        if metric is None:
            raise ValueError(f"Metric {metric_id} not found in configuration.")

        if metric.radio_only and not metric.numerical_only:
            return ["radio_button"]
        elif metric.numerical_only and not metric.radio_only:
            return ["numerical"]
        else:
            # This covers the case where both are True or both are False.
            return ["numerical", "radio_button"]

    @classmethod
    def get_metric_config(cls, metric_id: str, metrics_file_name: str) -> Dict[str, Any]:
        """Load a specific metric configuration.

        Args:
            metric_id: The metric slug to load (e.g., 'task-is-clear').
            metrics_file_name: The metrics file name (e.g., 'metrics_002').

        Returns:
            The metric configuration dictionary.

        Raises:
            ValueError: If the metric is not found or the metric file is invalid.
        """
        try:
            # Load metrics config
            metrics_config = cls.load(metrics_file_name)

            # Get the specific metric
            metric = metrics_config.get_metric(metric_id)
            if metric is None:
                raise ValueError(f"Metric {metric_id} not found in {metrics_file_name}")

            # Convert to dict and add version
            metric_dict = metric.model_dump()
            metric_dict["file_version"] = metrics_config.version
            return metric_dict

        except FileNotFoundError:
            raise ValueError(f"Metric file not found: {metrics_file_name}")
        except Exception as e:
            raise ValueError(f"Error loading metric {metric_id} from {metrics_file_name}: {e}")

    @classmethod
    def load_and_dump_config(cls, metrics_file_name: str) -> Dict[str, Any]:
        """Load and dump the full metrics configuration.

        This is a convenience method for loading the metrics configuration and converting
        it to a dictionary format suitable for serialization, including the version.

        Args:
            metrics_file_name: Name of the metrics file (e.g., 'metrics_002')

        Returns:
            Dictionary containing the full metrics configuration

        Raises:
            FileNotFoundError: If the metrics file doesn't exist
            ValueError: If the metrics file is invalid
        """
        try:
            metrics_config = cls.load(metrics_file_name)
            return metrics_config.model_dump()
        except FileNotFoundError:
            raise FileNotFoundError(f"Metrics file not found: {metrics_file_name}")
        except Exception as e:
            raise ValueError(f"Error loading metrics file {metrics_file_name}: {e}")


if __name__ == "__main__":
    # Run with: PYTHONPATH=/root/projects/exercise-eval python src/schemas/metric_config_schema.py
    # Load metrics configuration
    metrics_config = MetricsConfig.load("metrics_002")

    # Print all metric sets
    print("\n=== Metric Sets ===")
    print(f"\nHelper Metrics ({len(metrics_config.helper_metrics)}):")
    print(sorted(metrics_config.helper_metrics))

    print(f"\nRadio Metrics ({len(metrics_config.radio_metrics)}):")
    print(sorted(metrics_config.radio_metrics))

    print(f"\nNumerical Metrics ({len(metrics_config.numerical_metrics)}):")
    print(sorted(metrics_config.numerical_metrics))

    print(f"\nRadio-Only Metrics ({len(metrics_config.radio_only_metrics)}):")
    print(sorted(metrics_config.radio_only_metrics))

    print(f"\nNumerical-Only Metrics ({len(metrics_config.numerical_only_metrics)}):")
    print(sorted(metrics_config.numerical_only_metrics))

    print(f"\nMutual Metrics ({len(metrics_config.mutual_metrics)}):")
    print(sorted(metrics_config.mutual_metrics))

    print(f"\nAll Metrics ({len(metrics_config.all_metrics)}):")
    print(sorted(metrics_config.all_metrics))

    print(f"\nBoolean Metrics ({len(metrics_config.bool_metrics)}):")
    print(sorted(metrics_config.bool_metrics))

    print(f"\nCategorical Metrics ({len(metrics_config.categorical_metrics)}):")
    print(sorted(metrics_config.categorical_metrics))

    print(f"\nAll Available Metrics ({len(metrics_config.get_available_metrics())}):")
    print(sorted(metrics_config.get_available_metrics()))

    # Validation checks
    print("\n=== Validation Checks ===")

    # Check 1: All metrics should be the union of radio-only, numerical-only, and mutual metrics
    expected_all_metrics = (
        metrics_config.radio_only_metrics
        | metrics_config.numerical_only_metrics
        | metrics_config.mutual_metrics
    )
    print(
        f"\n1. All metrics matches union of exclusive and mutual metrics: {metrics_config.all_metrics == expected_all_metrics}"
    )

    # Check 2: Radio metrics should be the union of radio-only and mutual metrics
    expected_radio_metrics = metrics_config.radio_only_metrics | metrics_config.mutual_metrics
    print(
        f"2. Radio metrics matches union of radio-only and mutual metrics: {metrics_config.radio_metrics == expected_radio_metrics}"
    )

    # Check 3: Numerical metrics should be the union of numerical-only and mutual metrics
    expected_numerical_metrics = (
        metrics_config.numerical_only_metrics | metrics_config.mutual_metrics
    )
    print(
        f"3. Numerical metrics matches union of numerical-only and mutual metrics: {metrics_config.numerical_metrics == expected_numerical_metrics}"
    )

    # Check 4: All available metrics should be the union of all metrics and helper metrics
    expected_available_metrics = metrics_config.all_metrics | metrics_config.helper_metrics
    print(
        f"4. All available metrics matches union of all metrics and helper metrics: {metrics_config.get_available_metrics() == expected_available_metrics}"
    )

    # Check 5: No overlap between radio-only and numerical-only metrics
    print(
        f"5. No overlap between radio-only and numerical-only metrics: {not (metrics_config.radio_only_metrics & metrics_config.numerical_only_metrics)}"
    )

    # Check 6: No overlap between helper metrics and any other metric set
    print(
        f"6. No overlap between helper metrics and all metrics: {not (metrics_config.helper_metrics & metrics_config.all_metrics)}"
    )

    # Print metric counts for verification
    print("\n=== Metric Counts ===")
    print(f"Radio-only metrics: {len(metrics_config.radio_only_metrics)}")
    print(f"Numerical-only metrics: {len(metrics_config.numerical_only_metrics)}")
    print(f"Mutual metrics: {len(metrics_config.mutual_metrics)}")
    print(f"Helper metrics: {len(metrics_config.helper_metrics)}")
    print(f"Boolean metrics: {len(metrics_config.bool_metrics)}")
    print(f"Categorical metrics: {len(metrics_config.categorical_metrics)}")
    print(f"Total metrics: {len(metrics_config.get_available_metrics())}")
    print(
        f"Sum of components: {len(metrics_config.radio_only_metrics) + len(metrics_config.numerical_only_metrics) + len(metrics_config.mutual_metrics) + len(metrics_config.helper_metrics)}"
    )
