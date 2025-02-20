"""Schema definitions for metrics and their value types."""

from enum import Enum
from typing import Any, Dict, List, Optional, Type, Union, cast

from pydantic import BaseModel, Field, GetCoreSchemaHandler, field_validator
from pydantic.functional_serializers import PlainSerializer
from pydantic_core import CoreSchema, core_schema
from typing_extensions import Annotated

# Create a serializer for enum values
EnumStr = PlainSerializer(lambda v: str(v), return_type=str, when_used="json")


class BloomLevel(str, Enum):
    """Bloom's Taxonomy levels."""

    NOT_SET = "not_set"
    REMEMBER = "1"
    UNDERSTAND = "2"
    APPLY = "3"
    ANALYZE = "4"
    NOT_APPLICABLE = "nA"

    __min_numeric = 1  # private class variables no accessible from outside - so they're not part of the enum instance
    __max_numeric = 4

    @classmethod
    def _normalize_value(cls, v: Any) -> str:
        """Convert input values to a string representation."""
        if v is None:
            return cls.NOT_SET
        if isinstance(v, float):
            if v.is_integer():
                return str(int(v))
            raise ValueError(f"Invalid float value: {v}. Must be a whole number.")
        if isinstance(v, int):
            return str(v)
        if isinstance(v, str):
            # If the string represents a number, convert it to the normalized string form.
            try:
                f = float(v)
                if f.is_integer():
                    return str(int(f))
            except ValueError:
                pass
            return v
        if isinstance(v, Enum):
            return v.value
        raise ValueError(f"Invalid type {type(v)} for value {v}")

    @classmethod
    def _validate(cls, v: Any) -> "BloomLevel":
        """Validate and convert input values."""
        if isinstance(v, cls):
            return v
        normalized = cls._normalize_value(v)
        # Allow special values without numeric validation
        if normalized in {cls.NOT_SET.value, cls.NOT_APPLICABLE.value}:
            return cls(normalized)
        # Must be an integer string within range
        try:
            num = int(normalized)
            if num < int(cls.__min_numeric):
                raise ValueError(f"Value '{v}' is below the minimum allowed {cls.__min_numeric}.")
            if num > int(cls.__max_numeric):
                raise ValueError(f"Value '{v}' is above the maximum allowed {cls.__max_numeric}.")
            return cls(normalized)
        except ValueError as e:
            if str(e).startswith("Value"):
                raise
            raise ValueError(f"Value '{v}' is not a valid integer.")

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        """Tell Pydantic to use our _validate function for conversion."""
        return core_schema.no_info_plain_validator_function(cls._validate)


class DifficultyLevel(str, Enum):
    """Exercise difficulty levels."""

    NOT_SET = "not_set"
    INTUITIVE = "0"
    FOUNDATIONAL = "1"
    INTERMEDIATE = "2"
    ADVANCED = "3"
    EXPERT = "4"
    NOT_APPLICABLE = "nA"

    __min_numeric = 0
    __max_numeric = 4

    @classmethod
    def _normalize_value(cls, v: Any) -> str:
        """Convert input values to a string representation."""
        if v is None:
            return cls.NOT_SET
        if isinstance(v, float):
            if v.is_integer():
                return str(int(v))
            raise ValueError(f"Invalid float value: {v}. Must be a whole number.")
        if isinstance(v, int):
            return str(v)
        if isinstance(v, str):
            # If the string represents a number, convert it to the normalized string form.
            try:
                f = float(v)
                if f.is_integer():
                    return str(int(f))
            except ValueError:
                pass
            return v
        if isinstance(v, Enum):
            return v.value
        raise ValueError(f"Invalid type {type(v)} for value {v}")

    @classmethod
    def _validate(cls, v: Any) -> "DifficultyLevel":
        """Validate and convert input values."""
        if isinstance(v, cls):
            return v
        normalized = cls._normalize_value(v)
        # Allow special values without numeric validation
        if normalized in {cls.NOT_SET.value, cls.NOT_APPLICABLE.value}:
            return cls(normalized)
        # Must be an integer string within range
        try:
            num = int(normalized)
            if num < int(cls.__min_numeric):
                raise ValueError(f"Value '{v}' is below the minimum allowed {cls.__min_numeric}.")
            if num > int(cls.__max_numeric):
                raise ValueError(f"Value '{v}' is above the maximum allowed {cls.__max_numeric}.")
            return cls(normalized)
        except ValueError as e:
            if str(e).startswith("Value"):
                raise
            raise ValueError(f"Value '{v}' is not a valid integer.")

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        """Tell Pydantic to use our _validate function for conversion."""
        return core_schema.no_info_plain_validator_function(cls._validate)


class ExerciseRelevance(str, Enum):
    """Exercise relevance levels."""

    NOT_SET = "not_set"
    IRRELEVANT = "0"
    SATISFACTORY = "1"
    CENTRAL_THEME = "2"
    NOT_APPLICABLE = "nA"

    __min_numeric = 0
    __max_numeric = 2

    @classmethod
    def _normalize_value(cls, v: Any) -> str:
        """Convert input values to a string representation."""
        if v is None:
            return cls.NOT_SET
        if isinstance(v, float):
            if v.is_integer():
                return str(int(v))
            raise ValueError(f"Invalid float value: {v}. Must be a whole number.")
        if isinstance(v, int):
            return str(v)
        if isinstance(v, str):
            # If the string represents a number, convert it to the normalized string form.
            try:
                f = float(v)
                if f.is_integer():
                    return str(int(f))
            except ValueError:
                pass
            return v
        if isinstance(v, Enum):
            return v.value
        raise ValueError(f"Invalid type {type(v)} for value {v}")

    @classmethod
    def _validate(cls, v: Any) -> "ExerciseRelevance":
        """Validate and convert input values."""
        if isinstance(v, cls):
            return v
        normalized = cls._normalize_value(v)
        # Allow special values without numeric validation
        if normalized in {cls.NOT_SET.value, cls.NOT_APPLICABLE.value}:
            return cls(normalized)
        # Must be an integer string within range
        try:
            num = int(normalized)
            if num < int(cls.__min_numeric):
                raise ValueError(f"Value '{v}' is below the minimum allowed {cls.__min_numeric}.")
            if num > int(cls.__max_numeric):
                raise ValueError(f"Value '{v}' is above the maximum allowed {cls.__max_numeric}.")
            return cls(normalized)
        except ValueError as e:
            if str(e).startswith("Value"):
                raise
            raise ValueError(f"Value '{v}' is not a valid integer.")

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        """Tell Pydantic to use our _validate function for conversion."""
        return core_schema.no_info_plain_validator_function(cls._validate)


# Type alias for any valid metric value with serialization
MetricValueType = Union[
    Annotated[BloomLevel, EnumStr],
    Annotated[DifficultyLevel, EnumStr],
    Annotated[ExerciseRelevance, EnumStr],
    bool,
]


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
