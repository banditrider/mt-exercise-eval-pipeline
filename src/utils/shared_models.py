"""Shared models for evaluation pipeline."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class MethodEvaluation(BaseModel):
    """Model for method evaluation results."""

    method: str
    technique_id: str
    score: float
    technique_metadata: Dict[str, Any]


class MetricResult(BaseModel):
    """Model for metric evaluation results."""

    metric_id: str
    evaluations: List[MethodEvaluation]
    exclusion_reason: Optional[str] = None


class EvaluationError(BaseModel):
    """Model for evaluation errors."""

    exercise_id: str
    method_id: str
    error_message: str
    error_type: Optional[str] = None
    error_details: Optional[Dict[str, Any]] = None
