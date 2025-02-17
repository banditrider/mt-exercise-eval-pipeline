"""Models for evaluation functionality."""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field

from src.utils.shared_models import EvaluationError, MethodEvaluation, MetricResult


class TaskStatus(str, Enum):
    """Status of an evaluation task."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ExerciseEvaluation(BaseModel):
    """Model for exercise evaluation results."""

    exercise_id: str
    metric_results: List[MetricResult]


class EvaluationRun(BaseModel):
    """Model for evaluation run results."""

    run_id: str
    timestamp: str
    duration_seconds: float
    duration_formatted: str
    num_exercises_in_dataset: int
    num_exercises_evaluated: int
    num_metrics_evaluated: int
    num_errors: int
    errors: List[EvaluationError]


class EvaluationOutput(BaseModel):
    """Model for complete evaluation output."""

    evaluation_run: EvaluationRun
    evaluation_config_reference: str
    technique_config_reference: str
    metrics_reference: str
    dataset_reference: str
    run_output_folder_path: str
    evaluations: List[ExerciseEvaluation]


class EvaluationTask(BaseModel):
    """Represents a single evaluation task."""

    task_id: str = Field(description="Unique identifier for the task")
    exercise_id: str = Field(description="ID of the exercise being evaluated")
    metric_id: str = Field(description="ID of the metric being evaluated")
    technique_id: str = Field(description="ID of the technique being used")

    # Task data
    exercise_data: Dict[str, Any] = Field(description="Exercise data to evaluate")
    technique_data: Dict[str, Any] = Field(description="Data needed for the technique")
    technique_config: Dict[str, Any] = Field(description="Configuration for the technique")
    metric_config: Dict[str, Any] = Field(description="Configuration for the metric")

    # Task status and results
    status: TaskStatus = Field(default=TaskStatus.PENDING, description="Current status of the task")
    result: Optional[MetricResult] = Field(
        default=None, description="Evaluation result if completed"
    )
    error: Optional[EvaluationError] = Field(default=None, description="Error details if failed")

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

    def fail(self, error: Union[EvaluationError, Exception]) -> None:
        """Mark the task as failed with error details."""
        self.status = TaskStatus.FAILED
        if isinstance(error, Exception):
            self.error = EvaluationError(
                exercise_id=self.exercise_id,
                method_id=self.technique_id,
                error_message=str(error),
                error_type=error.__class__.__name__,
            )
        else:
            self.error = error
        self.completed_at = datetime.now()
        if self.started_at:
            self.duration_seconds = (self.completed_at - self.started_at).total_seconds()


class TaskBatch(BaseModel):
    """Represents a batch of evaluation tasks."""

    batch_id: str = Field(description="Unique identifier for the batch")
    tasks: List[EvaluationTask] = Field(default_factory=list, description="Tasks in this batch")
    created_at: datetime = Field(
        default_factory=datetime.now, description="When the batch was created"
    )
    completed_at: Optional[datetime] = Field(default=None, description="When all tasks completed")

    @property
    def is_complete(self) -> bool:
        """Check if all tasks in the batch are completed or failed."""
        return all(task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED) for task in self.tasks)

    @property
    def pending_tasks(self) -> List[EvaluationTask]:
        """Get all pending tasks in the batch."""
        return [task for task in self.tasks if task.status == TaskStatus.PENDING]

    @property
    def running_tasks(self) -> List[EvaluationTask]:
        """Get all running tasks in the batch."""
        return [task for task in self.tasks if task.status == TaskStatus.RUNNING]

    @property
    def completed_tasks(self) -> List[EvaluationTask]:
        """Get all completed tasks in the batch."""
        return [task for task in self.tasks if task.status == TaskStatus.COMPLETED]

    @property
    def failed_tasks(self) -> List[EvaluationTask]:
        """Get all failed tasks in the batch."""
        return [task for task in self.tasks if task.status == TaskStatus.FAILED]

    def complete_batch(self) -> None:
        """Mark the batch as completed."""
        if self.is_complete and not self.completed_at:
            self.completed_at = datetime.now()
