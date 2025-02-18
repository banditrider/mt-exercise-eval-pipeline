"""Task models for evaluation pipeline."""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field

from src.schemas.evaluation_schema import MethodError, MethodMetadata, MetricResult


class TaskStatus(str, Enum):
    """Status of an evaluation task."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class EvaluationTask(BaseModel):
    """Represents a single evaluation task."""

    task_id: str = Field(description="Unique identifier for the task")
    technique_meta: MethodMetadata = Field(description="Metadata about the technique being used")

    # Task status and results
    status: TaskStatus = Field(default=TaskStatus.PENDING, description="Current status of the task")
    result: Optional[MetricResult] = Field(
        default=None, description="Evaluation result if completed"
    )
    error: Optional[MethodError] = Field(default=None, description="Error details if failed")

    # Timing information
    created_at: datetime = Field(
        default_factory=datetime.now, description="When the task was created"
    )
    started_at: Optional[datetime] = Field(
        default=None, description="When the task started running"
    )
    completed_at: Optional[datetime] = Field(default=None, description="When the task completed")
    duration_seconds: Optional[float] = Field(default=None, description="Task duration in seconds")

    def start(self) -> None:
        """Mark the task as started."""
        self.status = TaskStatus.RUNNING
        self.started_at = datetime.now()

    def complete(self, result: MetricResult) -> None:
        """Mark the task as completed with results."""
        self.status = TaskStatus.COMPLETED
        self.result = result
        self.completed_at = datetime.now()
        if self.started_at:
            self.duration_seconds = (self.completed_at - self.started_at).total_seconds()

    def fail(self, error: Union[MethodError, Exception]) -> None:
        """Mark the task as failed with error details."""
        self.status = TaskStatus.FAILED
        if isinstance(error, Exception):
            self.error = MethodError(
                exercise_id=self.technique_meta.exercise_id,
                method_id=self.technique_meta.technique_id,
                error_message=str(error),
                error_type=error.__class__.__name__,
                method_meta=self.technique_meta,
            )
        else:
            self.error = error
        self.completed_at = datetime.now()
        if self.started_at:
            self.duration_seconds = (self.completed_at - self.started_at).total_seconds()
