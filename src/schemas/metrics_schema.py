"""Schema definitions for metrics and their value types."""

from enum import Enum
from typing import Dict, Optional, Union

from pydantic import BaseModel, Field, validator  # type: ignore


class BloomLevel(str, Enum):
    """Bloom's Taxonomy levels."""

    NOT_SET = "not_set"
    REMEMBER = "1"
    UNDERSTAND = "2"
    APPLY = "3"
    ANALYZE = "4"
    NOT_APPLICABLE = "nA"

    @classmethod
    def _missing_(cls, value):
        """Handle integer inputs by converting them to strings."""
        if value is None:
            return cls.NOT_SET
        try:
            if isinstance(value, int):
                return cls(str(value))
        except ValueError:
            pass
        return None


class DifficultyLevel(str, Enum):
    """Exercise difficulty levels."""

    NOT_SET = "not_set"
    INTUITIVE = "0"
    FOUNDATIONAL = "1"
    INTERMEDIATE = "2"
    ADVANCED = "3"
    EXPERT = "4"
    NOT_APPLICABLE = "nA"

    @classmethod
    def _missing_(cls, value):
        """Handle integer inputs by converting them to strings."""
        if value is None:
            return cls.NOT_SET
        try:
            if isinstance(value, int):
                return cls(str(value))
        except ValueError:
            pass
        return None


class ExerciseRelevance(str, Enum):
    """Exercise relevance levels."""

    NOT_SET = "not_set"
    IRRELEVANT = "0"
    SATISFACTORY = "1"
    CENTRAL_THEME = "2"
    NOT_APPLICABLE = "nA"

    @classmethod
    def _missing_(cls, value):
        """Handle integer inputs by converting them to strings."""
        if value is None:
            return cls.NOT_SET
        try:
            if isinstance(value, int):
                return cls(str(value))
        except ValueError:
            pass
        return None


class BooleanMetricValue(BaseModel):
    """Model for boolean metric values with validation."""

    value: bool = Field(..., description="The boolean value of the metric")
    confidence: Optional[float] = Field(
        default=None, description="Optional confidence score between 0 and 1", ge=0, le=1
    )
    explanation: Optional[str] = Field(
        default=None, description="Optional explanation for the value"
    )

    @validator("value", pre=True)
    def convert_integer_bool(cls, v):
        """Convert integer 1/0 to boolean."""
        if isinstance(v, int) and v in (0, 1):
            return bool(v)
        return v


def calculate_gap(
    value1: Union[BloomLevel, DifficultyLevel], value2: Union[BloomLevel, DifficultyLevel]
) -> Union[int, str]:
    """Calculate the gap between two enum values.

    Args:
        value1: First value (typically the actual value)
        value2: Second value (typically the expected value)

    Returns:
        Integer gap if both values are numeric, 'nA' if either is not applicable or not set
    """
    if value1 in [
        BloomLevel.NOT_SET,
        BloomLevel.NOT_APPLICABLE,
        DifficultyLevel.NOT_SET,
        DifficultyLevel.NOT_APPLICABLE,
    ] or value2 in [
        BloomLevel.NOT_SET,
        BloomLevel.NOT_APPLICABLE,
        DifficultyLevel.NOT_SET,
        DifficultyLevel.NOT_APPLICABLE,
    ]:
        return "nA"
    return int(value1.value) - int(value2.value)


# Type alias for any valid metric value
MetricValueType = Union[BloomLevel, DifficultyLevel, ExerciseRelevance, BooleanMetricValue]


# Mapping of metric IDs to their expected value types
METRIC_TYPE_MAPPING: Dict[str, type] = {
    # Boolean metrics
    "task_is_clear": BooleanMetricValue,
    "task_is_solvable": BooleanMetricValue,
    "contains_misleading_extra_info": BooleanMetricValue,
    "contains_harmless_extra_info": BooleanMetricValue,
    "contains_relatable_extra_info": BooleanMetricValue,
    "uses_standard_notation_concepts": BooleanMetricValue,
    "task_is_specific_and_complete": BooleanMetricValue,
    "asks_for_exactly_one_solution": BooleanMetricValue,
    "asks_for_numerical_answer_only": BooleanMetricValue,
    "measurement_unit_is_clearly_stated": BooleanMetricValue,
    "solution_not_in_problem": BooleanMetricValue,
    "includes_solution_strategy": BooleanMetricValue,
    "realistic_data_used": BooleanMetricValue,
    "grounded_in_textbook": BooleanMetricValue,
    "uniform_option_style": BooleanMetricValue,
    "non_partial_options": BooleanMetricValue,
    "distinct_misconceptions": BooleanMetricValue,
    "single_correct_option": BooleanMetricValue,
    "bias_free_language": BooleanMetricValue,
    "llm_solution_generated": BooleanMetricValue,
    "llm_solution_is_correct": BooleanMetricValue,
    # Enum metrics
    "bloom_level_of_exercise": BloomLevel,
    "expected_bloom_level": BloomLevel,
    "exercise_difficulty_level": DifficultyLevel,
    "expected_student_difficulty_level": DifficultyLevel,
    "exercise_is_relevant_to_user_request": ExerciseRelevance,
}


class MetricValue(BaseModel):
    """Base model for metric values with validation."""

    @validator("*", pre=True)
    def convert_integer_bool(cls, v):
        """Convert integer 1/0 to boolean for boolean fields."""
        if isinstance(v, int) and v in (0, 1):
            return bool(v)
        return v
