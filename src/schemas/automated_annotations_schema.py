"""Schema definitions for exercise annotations."""

import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Literal, Optional, Union

from dateutil.parser import parse as parse_datetime  # type: ignore
from pydantic import BaseModel, Field, field_validator, model_serializer, validator  # type: ignore

from src.config import config
from src.schemas.annotation_common import BaseAnnotations, BaseExerciseAnnotation
from src.schemas.metrics_schema import (
    METRIC_TYPE_MAPPING,
    BloomLevel,
    DifficultyLevel,
    ExerciseRelevance,
    MetricValueType,
    validate_strict_bool,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def normalize_metric_id(metric_id: str) -> str:
    """Convert metric ID from dash format to underscore format.

    Args:
        metric_id: Metric ID to normalize

    Returns:
        Normalized metric ID using underscores
    """
    return metric_id.replace("-", "_")


class TechniqueAnnotation(BaseModel):
    """Model for technique-specific annotations."""

    metric_id: str = Field(..., description="The ID of the metric this annotation is for")
    score: MetricValueType = Field(..., description="The score assigned by this technique")

    @field_validator("score", mode="before")
    @classmethod
    def validate_score(
        cls, v: Any, info: Any
    ) -> Union[bool, BloomLevel, DifficultyLevel, ExerciseRelevance]:
        """Validate and convert score values based on their metric type.

        Args:
            v: The value to validate
            info: ValidationInfo object containing the model data

        Returns:
            The validated and converted value

        Raises:
            ValueError: If the value cannot be converted to a valid type
        """
        # Get the metric type from METRIC_TYPE_MAPPING
        metric_id = info.data.get("metric_id")
        if not metric_id:
            raise ValueError("metric_id is required to validate score")

        normalized_metric_id = normalize_metric_id(metric_id)
        metric_type = METRIC_TYPE_MAPPING.get(normalized_metric_id)
        if not metric_type:
            raise ValueError(f"Unknown metric type for metric_id: {metric_id}")

        # Convert based on the metric type
        if metric_type == bool:
            try:
                return validate_strict_bool(v)
            except ValueError as e:
                raise ValueError(f"Invalid boolean value for metric {metric_id}: {str(e)}")
        else:  # Enum type
            try:
                # For enums, we need to use their _validate method
                return metric_type._validate(v)
            except ValueError as e:
                raise ValueError(
                    f"Invalid {metric_type.__name__} value for metric {metric_id}: {str(e)}"
                )

    @model_serializer
    def serialize_model(self) -> Dict[str, Any]:
        """Custom serialization to ensure consistent string output for enum values."""
        score = self.score
        if isinstance(score, (BloomLevel, DifficultyLevel, ExerciseRelevance)):
            return {"metric_id": self.metric_id, "score": score.value}
        return {"metric_id": self.metric_id, "score": score}


# Type alias for the metrics structure
MetricsType = Dict[str, Dict[str, TechniqueAnnotation]]


class ExerciseAnnotation(BaseModel):
    """Base class for exercise annotations."""

    exercise_answer_type: Optional[Literal["radio_button", "numerical"]] = Field(
        None, description="The type of answer expected for the exercise"
    )
    metrics: Dict[str, Dict[str, TechniqueAnnotation]] = Field(default_factory=dict)
    quickNotes: str = Field(default="")
    isCompleted: bool = Field(default=False)
    last_updated: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @validator("metrics", pre=True)
    def normalize_metric_ids(cls, v):
        """Normalize metric IDs to use underscores."""
        if not v:
            return {}
        return {normalize_metric_id(k): v2 for k, v2 in v.items()}

    @validator("last_updated", pre=True)
    def parse_datetime(cls, v):
        """Parse datetime from string if needed."""
        if isinstance(v, str):
            return parse_datetime(v)
        return v

    def model_dump(self, **kwargs):
        """Custom serialization to normalize metric names."""
        data = super().model_dump(**kwargs)

        # Convert metric names from dashes to underscores
        normalized_metrics = {}
        for metric_id, techniques in data["metrics"].items():
            normalized_metric_id = normalize_metric_id(metric_id)
            normalized_metrics[normalized_metric_id] = techniques

        data["metrics"] = normalized_metrics
        return data

    def update_from_expert(
        self, metrics_data: Dict[str, Union[bool, str]], expert_id: str = "expert/kortemeyer"
    ) -> None:
        """Update metrics with expert annotations.

        Args:
            metrics_data: Dictionary of metric values from human annotations
            expert_id: ID of the expert (default: expert/kortemeyer)
        """
        logger.debug(f"Updating metrics for expert {expert_id} with data: {metrics_data}")

        # Get the configured metrics to include
        only_eval_metrics = (
            {
                normalize_metric_id(metric)
                for metric in config.evaluation.aggregation.only_eval_metrics
            }
            if config.evaluation.aggregation.only_eval_metrics
            else set()
        )

        for metric_id, value in metrics_data.items():
            # Skip gap metrics as they are computed
            if metric_id in ["cognitive_demand_gap", "difficulty_gap"]:
                logger.debug(f"Skipping gap metric: {metric_id}")
                continue

            # Normalize metric ID
            normalized_metric_id = normalize_metric_id(metric_id)

            # Skip if metric should not be included
            if only_eval_metrics and normalized_metric_id not in only_eval_metrics:
                logger.debug(f"Skipping metric {metric_id} as it's not in only_eval_metrics")
                continue

            # Initialize the technique dict if needed
            if normalized_metric_id not in self.metrics:
                self.metrics[normalized_metric_id] = {}

            try:
                # Get the metric type from METRIC_TYPE_MAPPING
                metric_type = METRIC_TYPE_MAPPING.get(normalized_metric_id)
                if metric_type is None:
                    logger.warning(f"Unknown metric type for {normalized_metric_id}, skipping")
                    continue

                # Create technique annotation with normalized metric_id for proper validation
                technique_value = TechniqueAnnotation(metric_id=normalized_metric_id, score=value)

                # Add the expert's annotation
                self.metrics[normalized_metric_id][expert_id] = technique_value
                logger.debug(
                    f"Added {normalized_metric_id} annotation: {technique_value.model_dump_json()}"
                )
            except (ValueError, TypeError) as e:
                logger.warning(f"Error converting value for {normalized_metric_id}: {e}")
                continue


class Annotations(BaseAnnotations):
    """Root model for annotations."""

    annotations: Dict[str, ExerciseAnnotation] = Field(
        default_factory=dict, description="Dictionary mapping exercise IDs to their annotations"
    )

    @classmethod
    def from_expert_annotations(
        cls, expert_file_path: str, expert_id: str = "expert/kortemeyer"
    ) -> "Annotations":
        """Create annotations from expert annotations file.

        Args:
            expert_file_path: Path to the expert annotations JSON file
            expert_id: ID of the expert (default: expert/kortemeyer)

        Returns:
            New Annotations instance with the expert's annotations
        """
        logger.info(f"Loading expert annotations from {expert_file_path}")

        # Create new annotations instance
        annotations = cls()

        # Load dataset for answer types
        answer_types = {}
        try:
            from src.utils.paths import get_dataset_path

            dataset_path = get_dataset_path()
            logger.debug(f"Loading dataset from {dataset_path}")
            with open(dataset_path, "r") as f:
                dataset = json.load(f)

            for entry in dataset:
                exercise_id = entry.get("exercise_uuid")
                if exercise_id and "exercise" in entry:
                    answer_type = entry["exercise"].get("answer_type")
                    if answer_type:
                        answer_types[exercise_id] = answer_type

            logger.debug(f"Loaded {len(answer_types)} exercise answer types from dataset")
        except Exception as e:
            logger.error(f"Error loading dataset for answer types: {e}")
            answer_types = {}

        # Load expert annotations
        with open(expert_file_path, "r") as f:
            expert_data = json.load(f)
            logger.debug(f"Loaded expert data: {json.dumps(expert_data, indent=2)}")

        # Convert each annotation
        for exercise_id, exercise_data in expert_data.get("annotations", {}).items():
            logger.debug(f"Converting exercise {exercise_id}")

            # Create exercise annotation
            exercise_annotation = ExerciseAnnotation(
                exercise_answer_type=answer_types.get(exercise_id),
                quickNotes=exercise_data.get("quickNotes", ""),
                isCompleted=exercise_data.get("isCompleted", False),
                last_updated=exercise_data.get("last_updated", datetime.now().isoformat()),
            )

            # Update with expert metrics
            exercise_annotation.update_from_expert(
                exercise_data.get("metrics", {}), expert_id=expert_id
            )

            # Add to annotations
            annotations.annotations[exercise_id] = exercise_annotation
            logger.debug(
                f"Added annotation for {exercise_id}: {exercise_annotation.model_dump_json()}"
            )

        return annotations

    def update_from_expert(self, expert_file: str, expert_id: str = "expert/kortemeyer") -> None:
        """Update annotations from expert annotations file.

        Args:
            expert_file: Path to expert annotations file
            expert_id: ID of the expert (default: expert/kortemeyer)
        """
        logger.info(f"Updating annotations from {expert_file}")

        with open(expert_file) as f:
            expert_data = json.load(f)

        for exercise_id, expert_annotation in expert_data["annotations"].items():
            # Create new annotation if it doesn't exist
            if exercise_id not in self.annotations:
                self.annotations[exercise_id] = ExerciseAnnotation()

            # Update base fields
            annotation = self.annotations[exercise_id]
            annotation.quickNotes = expert_annotation.get("quickNotes", annotation.quickNotes)
            annotation.isCompleted = expert_annotation.get("isCompleted", annotation.isCompleted)

            # Parse and update last_updated
            if "last_updated" in expert_annotation:
                annotation.last_updated = parse_datetime(expert_annotation["last_updated"])

            # Update metrics
            for metric_id, value in expert_annotation.get("metrics", {}).items():
                if metric_id not in annotation.metrics:
                    annotation.metrics[metric_id] = {}

                metric_type = METRIC_TYPE_MAPPING.get(metric_id)
                if metric_type is None:
                    logger.warning(f"Unknown metric type for {metric_id}, skipping")
                    continue

                # Convert value to appropriate type
                if metric_type == bool:
                    score = bool(value)
                else:
                    score = metric_type(value)

                # Create technique annotation
                annotation.metrics[metric_id][expert_id] = TechniqueAnnotation(
                    metric_id=metric_id, score=score
                )

            logger.debug(
                f"Updated annotation for {exercise_id}: {annotation.model_dump_json(indent=2)}"
            )
