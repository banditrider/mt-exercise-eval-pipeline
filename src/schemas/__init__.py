"""Schema definitions for the exercise evaluation system."""

from src.schemas.automated_annotations_schema import (
    Annotations,
    ExerciseAnnotation,
    TechniqueAnnotation,
)
from src.schemas.metrics_schema import METRIC_TYPE_MAPPING, MetricValueType, validate_strict_bool

__all__ = [
    "METRIC_TYPE_MAPPING",
    "MetricValueType",
    "validate_strict_bool",
    "Annotations",
    "ExerciseAnnotation",
    "TechniqueAnnotation",
]
