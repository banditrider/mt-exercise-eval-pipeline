"""Schema definitions for evaluation models."""

from datetime import datetime
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field  # type: ignore

from src.schemas.task_status import TaskStatus


class MethodMetadata(BaseModel):
    """Model for method metadata."""

    exercise_id: str = Field(description="ID of the exercise being evaluated")
    metric_id: str = Field(description="ID of the metric being evaluated")
    technique_id: str = Field(description="Method-specific technique identifier")
    metrics_file_name: str = Field(description="Name of the metrics file (e.g., 'metrics_002')")


class MethodEvaluation(BaseModel):
    """Model for method evaluation results."""

    exercise_id: str
    metric_id: str
    technique_id: str
    metrics_file_name: str
    method: str
    score: Union[float, bool]
    evaluation_details: Dict[str, Any]


class MethodError(BaseModel):
    """Model for method evaluation errors."""

    exercise_id: str
    method_id: str
    error_message: str
    error_type: Optional[str] = None
    error_details: Optional[Dict[str, Any]] = None
    method_meta: MethodMetadata


class TaskError(BaseModel):
    """Model for task errors in the failed_tasks.jsonl file."""

    message: str
    type: str
    traceback: Optional[str] = None
    details: Optional[Dict[str, Any]] = None


class FailedTaskEntry(BaseModel):
    """Model for entries in the failed_tasks.jsonl file."""

    task_id: str
    timestamp: datetime
    method_metadata: MethodMetadata
    error: TaskError


class SuccessfulTaskEntry(BaseModel):
    """Model for entries in the successful_tasks.jsonl file."""

    task_id: str
    timestamp: datetime
    method_metadata: MethodMetadata
    duration_seconds: float


class MetricResult(BaseModel):
    """Model for metric evaluation results."""

    metric_id: str
    evaluations: List[MethodEvaluation]
    exclusion_reason: Optional[str] = None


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


class EvaluationOutput(BaseModel):
    """Model for complete evaluation output."""

    evaluation_run: EvaluationRun
    evaluation_config_reference: str
    technique_config_reference: str
    metrics_file_name: str
    dataset_reference: str
    run_output_folder_path: str
    evaluations: List[ExerciseEvaluation]


class TaskResult(BaseModel):
    """Model for task evaluation results."""

    task_id: str
    technique_meta: MethodMetadata
    evaluations: List[MethodEvaluation]
    error: Optional[MethodError] = None
    status: TaskStatus = TaskStatus.PENDING
