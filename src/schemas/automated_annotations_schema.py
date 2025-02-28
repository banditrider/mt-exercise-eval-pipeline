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
from src.schemas.score_entry_schema import ScoreEntry
from src.utils.logger import get_logger

logger = get_logger(__name__)


def normalize_metric_id(metric_id: str) -> str:
    """Normalize a metric ID by replacing hyphens with underscores."""
    return metric_id.replace("-", "_")


class TechniqueAnnotation(BaseModel):
    """Represents an annotation from a specific technique."""

    score_entry: Optional[ScoreEntry] = None  # New field to store the full score entry
    score: Optional[Union[bool, int, float, str]] = None  # Keep for backwards compatibility
    metadata: Dict[str, str] = Field(
        default_factory=dict
    )  # Additional metadata for this annotation

    def __init__(self, **data):
        """Initialize the TechniqueAnnotation, handling both old and new formats."""
        super().__init__(**data)
        # If we have a score_entry, ensure score is synced with normalized_score
        if self.score_entry and self.score is None:
            self.score = self.score_entry.normalized_score
        # If we only have a score, create a minimal ScoreEntry
        elif self.score_entry is None and self.score is not None:
            # Note: This creates a minimal ScoreEntry. Some fields will be None/empty
            # For backwards compatibility, when only score is provided, use it as both raw and normalized
            self.score_entry = ScoreEntry(
                raw_score=self.score,
                score_type=type(self.score).__name__,
                file_path="",
                exercise_id="",  # Will be set by parent
                metric_id="",  # Will be set by parent
                technique_id="",  # Will be set by parent
                date="",
                answer_type="",
                normalized_score=self.score,  # Use same value for normalized score
            )

    @model_serializer
    def serialize_model(self) -> dict:
        """Custom serialization to maintain backwards compatibility and proper ScoreEntry format."""
        # Use normalized_score for the score field
        data = {
            "score": self.score_entry.normalized_score if self.score_entry else self.score,
            "metadata": self.metadata,
        }
        if self.score_entry:
            # Use the to_dict method to convert ScoreEntry to a dictionary
            data["score_entry"] = self.score_entry.to_dict()
        return data


# Type alias for the metrics structure
MetricsType = Dict[str, Dict[str, TechniqueAnnotation]]


class ExerciseAnnotation(BaseModel):
    """Represents annotations for a single exercise."""

    exercise_answer_type: str = ""
    metrics: MetricsType = Field(default_factory=dict)
    quickNotes: str = ""
    isCompleted: bool = False
    last_updated: Optional[datetime] = Field(default_factory=lambda: datetime.now(timezone.utc))

    @validator("metrics", pre=True)
    def normalize_metric_ids(cls, v):
        """Normalize metric IDs to use underscores."""
        if not v:
            return {}
        return {normalize_metric_id(k): v2 for k, v2 in v.items()}

    @field_validator("last_updated", mode="before")
    def parse_datetime(cls, v):
        """Parse datetime from string if needed."""
        if v is None:
            return datetime.now(timezone.utc)
        if isinstance(v, str):
            return parse_datetime(v)
        return v

    @model_serializer
    def serialize_model(self) -> dict:
        """Custom serialization to ensure proper handling of nested objects."""
        return {
            "exercise_answer_type": self.exercise_answer_type,
            "metrics": self.metrics,
            "quickNotes": self.quickNotes,
            "isCompleted": self.isCompleted,
            "last_updated": self.last_updated.isoformat() if self.last_updated else None,
        }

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
                technique_value = TechniqueAnnotation(
                    score_entry=ScoreEntry(
                        raw_score=value,
                        score_type=type(value).__name__,
                        file_path="",
                        exercise_id="",
                        metric_id="",
                        technique_id="",
                        date="",
                        answer_type="",
                        normalized_score=value,
                    )
                )

                # Add the expert's annotation
                self.metrics[normalized_metric_id][expert_id] = technique_value
                logger.debug(
                    f"Added {normalized_metric_id} annotation: {technique_value.model_dump_json()}"
                )
            except (ValueError, TypeError) as e:
                logger.warning(f"Error converting value for {normalized_metric_id}: {e}")
                continue


class Annotations(BaseAnnotations):
    """Container for all annotations."""

    annotations: Dict[str, ExerciseAnnotation] = Field(default_factory=dict)
    discarded_annotations: Dict[str, list] = Field(
        default_factory=lambda: {"no_solution_generated": [], "answer_type_not_matching": []}
    )

    @model_serializer
    def serialize_model(self) -> dict:
        """Custom serialization to ensure proper handling of nested objects."""
        return {
            "annotations": self.annotations,
            "discarded_annotations": self.discarded_annotations,
        }

    @classmethod
    def from_expert_annotations(cls, file_path: str) -> "Annotations":
        """Create an Annotations object from expert annotations file."""
        from src.utils.score_entries import load_human_annotations

        # Use score_entries.load_human_annotations to get ScoreEntry objects
        score_entries = load_human_annotations(file_path)

        # Convert ScoreEntry objects to our format
        annotations = cls()
        for entry in score_entries:
            if entry.exercise_id not in annotations.annotations:
                annotations.annotations[entry.exercise_id] = ExerciseAnnotation()

            exercise_annotation = annotations.annotations[entry.exercise_id]
            metric_id = normalize_metric_id(entry.metric_id)

            if metric_id not in exercise_annotation.metrics:
                exercise_annotation.metrics[metric_id] = {}

            technique_annotation = TechniqueAnnotation(score_entry=entry)
            exercise_annotation.metrics[metric_id]["expert/kortemeyer"] = technique_annotation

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
                    score_entry=ScoreEntry(
                        raw_score=score,
                        score_type=type(score).__name__,
                        file_path="",
                        exercise_id=exercise_id,
                        metric_id=metric_id,
                        technique_id="",
                        date="",
                        answer_type="",
                        normalized_score=score,
                    )
                )

            logger.debug(
                f"Updated annotation for {exercise_id}: {annotation.model_dump_json(indent=2)}"
            )
