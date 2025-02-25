"""Schema definitions for evaluation models."""

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union
from uuid import UUID

from pydantic import BaseModel, Field  # type: ignore

from src.schemas.base_schema import UUIDSerializerMixin
from src.schemas.task_status import TaskStatus


class TechniqueId(UUIDSerializerMixin):
    """Base model for technique identifiers.

    Each evaluation method should subclass this to define its specific technique ID format.
    The base class provides common functionality for parsing and validating technique IDs.
    """

    method_name: str = Field(..., description="Name of the evaluation method")
    raw_id: str = Field(..., description="Raw technique identifier string")

    @classmethod
    def parse(cls, technique_id: str) -> "TechniqueId":
        """Parse a technique ID string into its components.

        Args:
            technique_id: The full technique identifier string

        Returns:
            TechniqueId instance with parsed components

        Raises:
            ValueError: If the technique ID format is invalid
        """
        parts = technique_id.split("/")
        if not parts:
            raise ValueError("Empty technique ID")

        return cls(method_name=parts[0], raw_id=technique_id)

    def validate(self) -> None:
        """Validate that this technique ID follows the required format.

        This base implementation only checks that the method name is not empty.
        Subclasses should override this to implement method-specific validation.

        Raises:
            ValueError: If the technique ID format is invalid
        """
        if not self.method_name:
            raise ValueError("Method name cannot be empty")


class BaseTechniqueConfig(UUIDSerializerMixin):
    """Base model for technique-specific configuration.

    Each evaluation method should subclass this to define its specific configuration schema.
    The base class provides common functionality for loading and validating technique configs.
    """

    technique_id: str = Field(..., description="The technique identifier this config is for")

    def validate_technique_id(self) -> None:
        """Validate that the technique ID matches this config's requirements.

        This should be overridden by subclasses to implement method-specific validation.

        Raises:
            ValueError: If the technique ID is invalid for this config type
        """
        TechniqueId.parse(self.technique_id).validate()


class MethodMetadata(UUIDSerializerMixin):
    """Model for method metadata."""

    exercise_id: str = Field(description="ID of the exercise being evaluated")
    metric_id: str = Field(description="ID of the metric being evaluated")
    technique_id: str = Field(description="Method-specific technique identifier")
    metrics_file_name: str = Field(description="Name of the metrics file (e.g., 'metrics_002')")


class MethodEvaluation(UUIDSerializerMixin):
    """Model for method evaluation results."""

    exercise_id: str
    metric_id: str
    technique_id: str
    metrics_file_name: str
    method: str
    score: Union[float, bool, int, str]
    evaluation_details: Dict[str, Any]


class MethodError(UUIDSerializerMixin):
    """Model for method evaluation errors."""

    exercise_id: str
    method_id: str
    error_message: str
    error_type: Optional[str] = None
    error_details: Optional[Dict[str, Any]] = None
    method_meta: MethodMetadata


class TaskError(UUIDSerializerMixin):
    """Model for task errors in the failed_tasks.jsonl file."""

    message: str
    type: str
    traceback: Optional[str] = None
    details: Optional[Dict[str, Any]] = None


class FailedTaskEntry(UUIDSerializerMixin):
    """Model for entries in the failed_tasks.jsonl file."""

    task_id: str
    timestamp: datetime
    method_metadata: MethodMetadata
    error: TaskError


class SuccessfulTaskEntry(UUIDSerializerMixin):
    """Model for entries in the successful_tasks.jsonl file."""

    task_id: str
    timestamp: datetime
    method_metadata: MethodMetadata
    duration_seconds: float


class MetricResult(UUIDSerializerMixin):
    """Model for metric evaluation results."""

    metric_id: str
    evaluations: List[MethodEvaluation]
    exclusion_reason: Optional[str] = None


class ExerciseEvaluation(UUIDSerializerMixin):
    """Model for exercise evaluation results."""

    exercise_id: str
    metric_results: List[MetricResult]


class EvaluationRun(UUIDSerializerMixin):
    """Model for evaluation run results."""

    run_id: str
    timestamp: str
    duration_seconds: float
    duration_formatted: str
    num_exercises_in_dataset: int
    num_exercises_evaluated: int
    num_metrics_evaluated: int
    num_errors: int


class EvaluationOutput(UUIDSerializerMixin):
    """Model for complete evaluation output."""

    evaluation_run: EvaluationRun
    evaluation_config_reference: str
    technique_config_reference: str
    metrics_file_name: str
    dataset_reference: str
    run_output_folder_path: str
    evaluations: List[ExerciseEvaluation]


class TaskResult(UUIDSerializerMixin):
    """Model for task evaluation results."""

    task_id: str
    technique_meta: MethodMetadata
    evaluations: List[MethodEvaluation]
    error: Optional[MethodError] = None
    status: TaskStatus = TaskStatus.PENDING


class SkippedTaskEntry(BaseModel):
    """Entry for a skipped task in the evaluation pipeline.

    This represents a task that was skipped due to missing required data.
    """

    task_id: str = Field(..., description="Unique identifier for the task")
    timestamp: datetime = Field(..., description="When the task was skipped")
    method_metadata: MethodMetadata = Field(..., description="Metadata about the method being used")
    message: str = Field(..., description="Detailed message about why the task was skipped")
