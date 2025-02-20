"""Schemas for batch processing functionality."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class BatchRequest(BaseModel):
    """Model for a single request in a batch input file."""

    custom_id: str = Field(description="Task ID in format: exercise_id_metric_id_technique_id")
    method: str = Field(default="POST", description="HTTP method for the request")
    url: str = Field(
        default="/v1/chat/completions", description="OpenAI API endpoint for the request"
    )
    body: Dict[str, Any] = Field(description="Request body containing model, messages, etc.")


class BatchMetadata(BaseModel):
    """Model for tracking batch job metadata."""

    batch_id: str = Field(description="OpenAI batch job ID")
    metric_id: str = Field(description="ID of the metric being evaluated")
    model: str = Field(description="Model being used for evaluation")
    status: str = Field(description="Current status of the batch job")
    input_file_id: str = Field(description="ID of the uploaded input file")
    output_file_id: Optional[str] = Field(
        default=None, description="ID of the output file (when completed)"
    )
    error_file_id: Optional[str] = Field(default=None, description="ID of the error file (if any)")
    created_at: datetime = Field(description="When the batch was created")
    completed_at: Optional[datetime] = Field(
        default=None, description="When the batch completed (if completed)"
    )
    request_counts: Dict[str, int] = Field(
        default_factory=lambda: {"total": 0, "completed": 0, "failed": 0},
        description="Counts of total, completed, and failed requests",
    )
    technique_ids: List[str] = Field(description="List of technique IDs included in this batch")
