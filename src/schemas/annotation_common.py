"""Common schema definitions for annotations."""

from datetime import datetime
from typing import Dict, Generic, TypeVar

from pydantic import BaseModel, Field  # type: ignore

# Type variable for the metrics type
MetricsT = TypeVar("MetricsT")


class BaseExerciseAnnotation(BaseModel, Generic[MetricsT]):
    """Base model for exercise annotations.

    This is used by both human and automated annotations, with different metrics types.
    """

    metrics: MetricsT
    quickNotes: str = Field(
        default="",
        description="Optional notes for the exercise. Usually not populated for automated annotations.",
    )
    isCompleted: bool = Field(
        default=False,
        description="Whether the annotation is complete. Usually not populated for automated annotations.",
    )
    last_updated: datetime = Field(
        ...,
        description="Timestamp of the last update. Usually not populated for automated annotations.",
    )


class BaseAnnotations(BaseModel, Generic[MetricsT]):
    """Base model for collections of annotations.

    This is used by both human and automated annotations, with different annotation types.
    """

    annotations: Dict[str, BaseExerciseAnnotation[MetricsT]] = Field(
        description="Exercise ID to annotation mapping"
    )

    class Config:
        """Pydantic model configuration."""

        json_encoders = {datetime: lambda v: v.isoformat()}
