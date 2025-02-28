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
        """Get set of all available metric IDs.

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
