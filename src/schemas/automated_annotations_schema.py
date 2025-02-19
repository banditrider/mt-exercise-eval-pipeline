"""Schema definitions for exercise annotations."""

import json
from datetime import datetime, timezone
from typing import Dict, Optional, Union

from dateutil.parser import parse as parse_datetime  # type: ignore
from pydantic import BaseModel, Field, validator  # type: ignore

from src.schemas.annotation_common import BaseAnnotations, BaseExerciseAnnotation
from src.schemas.metrics_schema import METRIC_TYPE_MAPPING, BooleanMetricValue, MetricValueType
from src.utils.logger import get_logger

logger = get_logger(__name__)


class TechniqueAnnotation(BaseModel):
    """Model for technique-specific annotations."""

    score: MetricValueType = Field(..., description="The score assigned by this technique")
    confidence: Optional[float] = Field(
        default=None, description="Confidence score between 0 and 1", ge=0, le=1
    )
    explanation: Optional[str] = Field(default=None, description="Explanation for the score")


# Type alias for the metrics structure
MetricsType = Dict[str, Dict[str, TechniqueAnnotation]]


class ExerciseAnnotation(BaseModel):
    """Base class for exercise annotations."""

    metrics: Dict[str, Dict[str, TechniqueAnnotation]] = Field(default_factory=dict)
    quickNotes: str = Field(default="")
    isCompleted: bool = Field(default=False)
    last_updated: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @validator("last_updated", pre=True)
    def parse_datetime(cls, v):
        """Parse datetime from string if needed."""
        if isinstance(v, str):
            return parse_datetime(v)
        return v

    def update_from_expert(
        self, metrics_data: Dict[str, Union[bool, str]], expert_id: str = "expert/kortemeyer"
    ) -> None:
        """Update metrics with expert annotations.

        Args:
            metrics_data: Dictionary of metric values from human annotations
            expert_id: ID of the expert (default: expert/kortemeyer)
        """
        logger.debug(f"Updating metrics for expert {expert_id} with data: {metrics_data}")

        for metric_id, value in metrics_data.items():
            # Skip gap metrics as they are computed
            if metric_id in ["cognitive_demand_gap", "difficulty_gap"]:
                logger.debug(f"Skipping gap metric: {metric_id}")
                continue

            # Get the expected type for this metric
            metric_type = METRIC_TYPE_MAPPING.get(metric_id)
            if not metric_type:
                logger.warning(f"Unknown metric type for {metric_id}, skipping")
                continue

            # Initialize the technique dict if needed
            if metric_id not in self.metrics:
                self.metrics[metric_id] = {}

            # Convert the value to the appropriate type
            if metric_type == BooleanMetricValue:
                logger.debug(f"Converting boolean metric {metric_id}: {value}")
                technique_value = TechniqueAnnotation(score=BooleanMetricValue(value=bool(value)))
            else:  # Enum types
                logger.debug(f"Converting enum metric {metric_id}: {value}")
                technique_value = TechniqueAnnotation(score=metric_type(value))

            # Add the expert's annotation
            self.metrics[metric_id][expert_id] = technique_value
            logger.debug(f"Added {metric_id} annotation: {technique_value.model_dump_json()}")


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

        # Load expert annotations
        with open(expert_file_path, "r") as f:
            expert_data = json.load(f)
            logger.debug(f"Loaded expert data: {json.dumps(expert_data, indent=2)}")

        # Convert each annotation
        for exercise_id, exercise_data in expert_data.get("annotations", {}).items():
            logger.debug(f"Converting exercise {exercise_id}")

            # Create exercise annotation
            exercise_annotation = ExerciseAnnotation(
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
                if metric_type == BooleanMetricValue:
                    score = BooleanMetricValue(value=value)
                else:
                    score = metric_type(value)

                # Create technique annotation
                annotation.metrics[metric_id][expert_id] = TechniqueAnnotation(score=score)

            logger.debug(
                f"Updated annotation for {exercise_id}: {annotation.model_dump_json(indent=2)}"
            )
