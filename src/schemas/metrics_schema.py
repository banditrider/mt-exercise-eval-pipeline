"""Schema definitions for metrics and their value types."""

from enum import Enum
from typing import Dict, Optional, Union

from pydantic import BaseModel, Field, field_validator  # type: ignore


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
        """Handle various input types for conversion.

        Accepts:
        - Integers (1-4)
        - Floats (1.0-4.0)
        - Strings ("1"-"4", "1.0"-"4.0")
        """
        if value is None:
            return cls.NOT_SET

        # Handle float inputs
        if isinstance(value, float):
            # Check if it's a whole number
            if value.is_integer() and 1 <= value <= 4:
                str_value = str(int(value))
                try:
                    return next(m for m in cls if m.value == str_value)
                except StopIteration:
                    return None
            return None

        # Handle string inputs that might be floats
        if isinstance(value, str):
            try:
                float_val = float(value)
                if float_val.is_integer() and 1 <= float_val <= 4:
                    str_value = str(int(float_val))
                    try:
                        return next(m for m in cls if m.value == str_value)
                    except StopIteration:
                        return None
            except ValueError:
                pass

        # Handle integer inputs
        if isinstance(value, int):
            if 1 <= value <= 4:
                str_value = str(value)
                try:
                    return next(m for m in cls if m.value == str_value)
                except StopIteration:
                    return None
            return None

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
        """Handle various input types for conversion.

        Accepts:
        - Integers (0-4)
        - Floats (0.0-4.0)
        - Strings ("0"-"4", "0.0"-"4.0")
        """
        if value is None:
            return cls.NOT_SET

        # Handle float inputs
        if isinstance(value, float):
            # Check if it's a whole number
            if value.is_integer() and 0 <= value <= 4:
                str_value = str(int(value))
                try:
                    return next(m for m in cls if m.value == str_value)
                except StopIteration:
                    return None
            return None

        # Handle string inputs that might be floats
        if isinstance(value, str):
            try:
                float_val = float(value)
                if float_val.is_integer() and 0 <= float_val <= 4:
                    str_value = str(int(float_val))
                    try:
                        return next(m for m in cls if m.value == str_value)
                    except StopIteration:
                        return None
            except ValueError:
                pass

        # Handle integer inputs
        if isinstance(value, int):
            if 0 <= value <= 4:
                str_value = str(value)
                try:
                    return next(m for m in cls if m.value == str_value)
                except StopIteration:
                    return None
            return None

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
        """Handle various input types for conversion.

        Accepts:
        - Integers (0-2)
        - Floats (0.0-2.0)
        - Strings ("0"-"2", "0.0"-"2.0")
        """
        if value is None:
            return cls.NOT_SET

        # Handle float inputs
        if isinstance(value, float):
            # Check if it's a whole number
            if value.is_integer() and 0 <= value <= 2:
                str_value = str(int(value))
                try:
                    return next(m for m in cls if m.value == str_value)
                except StopIteration:
                    return None
            return None

        # Handle string inputs that might be floats
        if isinstance(value, str):
            try:
                float_val = float(value)
                if float_val.is_integer() and 0 <= float_val <= 2:
                    str_value = str(int(float_val))
                    try:
                        return next(m for m in cls if m.value == str_value)
                    except StopIteration:
                        return None
            except ValueError:
                pass

        # Handle integer inputs
        if isinstance(value, int):
            if 0 <= value <= 2:
                str_value = str(value)
                try:
                    return next(m for m in cls if m.value == str_value)
                except StopIteration:
                    return None
            return None

        return None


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
MetricValueType = Union[BloomLevel, DifficultyLevel, ExerciseRelevance, bool]


def validate_strict_bool(value: Union[bool, int, float, str]) -> bool:
    """Validate boolean values with strict rules.

    Only accepts:
    - True/False
    - 1/0 (int)
    - 1.0/0.0 (float)
    - "1"/"0" (str)
    Rejects all other values including non-0/1 integers and floats.

    Args:
        value: The value to validate

    Returns:
        bool: The validated boolean value

    Raises:
        ValueError: If the value is not a valid boolean representation
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if value == 1 or value == 1.0:
            return True
        if value == 0 or value == 0.0:
            return False
    if isinstance(value, str):
        if value == "1":
            return True
        if value == "0":
            return False
    raise ValueError(
        f"Invalid boolean value: {value}. Must be True/False, 1/0, 1.0/0.0, or '1'/'0'"
    )


# Mapping of metric IDs to their expected value types
METRIC_TYPE_MAPPING: Dict[str, type] = {
    # Boolean metrics
    "task_is_clear": bool,
    "task_is_solvable": bool,
    "contains_misleading_extra_info": bool,
    "contains_harmless_extra_info": bool,
    "contains_relatable_extra_info": bool,
    "uses_standard_notation_concepts": bool,
    "task_is_specific_and_complete": bool,
    "asks_for_exactly_one_solution": bool,
    "asks_for_numerical_answer_only": bool,
    "measurement_unit_is_clearly_stated": bool,
    "solution_not_in_problem": bool,
    "includes_solution_strategy": bool,
    "realistic_data_used": bool,
    "grounded_in_textbook": bool,
    "uniform_option_style": bool,
    "non_partial_options": bool,
    "distinct_misconceptions": bool,
    "single_correct_option": bool,
    "bias_free_language": bool,
    "llm_solution_generated": bool,
    "llm_solution_is_correct": bool,
    # Enum metrics
    "bloom_level_of_exercise": BloomLevel,
    "expected_bloom_level": BloomLevel,
    "exercise_difficulty_level": DifficultyLevel,
    "expected_student_difficulty_level": DifficultyLevel,
    "exercise_is_relevant_to_user_request": ExerciseRelevance,
}


class MetricValue(BaseModel):
    """Base model for metric values with validation."""

    @field_validator("*", mode="before")
    @classmethod
    def validate_values(cls, v, info):
        """Validate values based on their expected type."""
        field_type = info.field_info.annotation

        # Handle boolean fields
        if field_type == bool:
            try:
                return validate_strict_bool(v)
            except ValueError as e:
                raise ValueError(f"Invalid boolean value: {v}. {str(e)}")

        # Handle enum fields
        if isinstance(field_type, type) and issubclass(field_type, Enum):
            result = field_type(v)  # This will use the _missing_ method if needed
            if result is None:
                raise ValueError(f"Invalid value {v} for {field_type.__name__}")
            return result

        return v
