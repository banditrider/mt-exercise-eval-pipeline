"""Base interface for evaluation methods."""

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from uuid import UUID

from src.schemas.evaluation_schema import MethodError, MethodEvaluation, MethodMetadata
from src.utils.logger import get_logger
from src.utils.paths import get_dataset_path, get_metric_file_path

logger = get_logger(__name__)


class EvaluationMethod(ABC):
    """Base class for all evaluation methods.

    This abstract class defines the interface that all evaluation methods must implement.
    Each evaluation method represents a different approach to evaluating exercises
    (e.g., LLM as a judge, automated testing, etc.).
    """

    def parse_technique_id(self, technique_id: str) -> Tuple[str, ...]:
        """Parse a technique ID into its components.

        Args:
            technique_id: The full technique identifier string.

        Returns:
            A tuple of components, split by '/'. First component is always the method name.
            Example: "llm-as-a-judge/subtype/v001/model" -> ("llm-as-a-judge", "subtype", "v001", "model")
        """
        return tuple(technique_id.split("/"))

    def load_exercise_data(self, exercise_id: str) -> Dict[str, Any]:
        """Load exercise data from the dataset.

        Args:
            exercise_id: The exercise UUID to load.

        Returns:
            The exercise data dictionary containing both exercise and solution data.

        Raises:
            ValueError: If the exercise is not found or the dataset file is invalid.
        """
        dataset_path = get_dataset_path()
        try:
            # Validate exercise_id is a valid UUID
            exercise_uuid = UUID(exercise_id)

            with open(dataset_path, "r") as f:
                dataset = json.load(f)

            # Dataset is an array, find the matching exercise
            for entry in dataset:
                if entry.get("exercise_uuid") == str(exercise_uuid):
                    # Return combined exercise and solution data
                    return {
                        "exercise": entry["exercise"],
                        "solution": entry["solution"],
                        "pre_exercise_history": entry.get("pre_exercise_history", []),
                        "post_exercise_history": entry.get("post_exercise_history", []),
                    }

            raise ValueError(f"Exercise {exercise_id} not found in dataset")

        except ValueError as e:
            if "invalid UUID" in str(e):
                raise ValueError(f"Invalid exercise_id format. Expected UUID, got: {exercise_id}")
            raise
        except FileNotFoundError:
            raise ValueError(f"Dataset file not found at {dataset_path}")
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON in dataset file: {dataset_path}")
        except KeyError as e:
            raise ValueError(f"Invalid dataset entry structure: missing required field {e}")

    def load_metric_config(self, metric_id: str, metrics_file_name: str) -> Dict[str, Any]:
        """Load metric configuration from the metric versions.

        Args:
            metric_id: The metric slug to load (e.g., 'task-is-clear').
            metrics_file_name: The metrics file name from the eval config (e.g., 'metrics_002').

        Returns:
            The metric configuration dictionary.

        Raises:
            ValueError: If the metric is not found or the metric file is invalid.
        """
        try:
            metric_path = get_metric_file_path(metrics_file_name)

            with open(metric_path, "r") as f:
                metric_file = json.load(f)

            # Validate metric file structure
            if "version" not in metric_file or "metrics" not in metric_file:
                raise ValueError(f"Invalid metric file structure in {metrics_file_name}")

            # Find the metric in the metrics array by metric_id
            for metric in metric_file["metrics"]:
                if metric.get("metric_id") == metric_id:
                    # Add version from the file to the metric config
                    metric["file_version"] = metric_file["version"]
                    return metric

            raise ValueError(f"Metric {metric_id} not found in {metrics_file_name}")

        except FileNotFoundError:
            raise ValueError(f"Metric file not found: {metric_path}")
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON in metric file: {metric_path}")
        except KeyError as e:
            raise ValueError(f"Invalid metric structure: missing required field {e}")

    @abstractmethod
    def validate_technique_id(self, technique_id: str) -> None:
        """Validate that a technique ID follows this method's required format.

        Args:
            technique_id: The full technique identifier string to validate.

        Raises:
            ValueError: If the technique ID doesn't follow the required format for this method.
        """
        pass

    @abstractmethod
    def get_config_from_technique_id(self, technique_id: str) -> Dict[str, Any]:
        """Derive configuration from the technique ID.

        This method should parse the technique ID components and return a configuration
        dictionary that can be used for evaluation. This replaces the old technique_config
        parameter.

        Args:
            technique_id: The full technique identifier string.

        Returns:
            A dictionary containing the configuration derived from the technique ID.

        Raises:
            ValueError: If the technique ID is invalid or missing required components.
        """
        pass

    @abstractmethod
    async def evaluate(
        self,
        technique_meta: MethodMetadata,
    ) -> List[Tuple[Union[float, bool], Dict[str, Any]]]:
        """Evaluate an exercise using this method.

        This is an asynchronous method that evaluates exercises using the configured technique.
        It should handle its own concurrency and respect the configured limits for
        simultaneous evaluations.

        Args:
            technique_meta: Metadata about the technique being used for evaluation.

        Returns:
            A list of tuples, each containing:
            - The computed evaluation score (float for regular metrics, bool for checkbox metrics)
            - A dictionary with complete technique metadata (including the LLM response,
              rendered prompt, any extra debug information, etc.)

        Raises:
            ValueError: If the evaluation fails or required data is missing.
        """
        pass
