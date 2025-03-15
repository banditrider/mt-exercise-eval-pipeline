"""Schema definitions for metrics and their value types."""

from abc import abstractmethod
from enum import Enum
from typing import Any, ClassVar, Dict, List, Optional, Type, Union, cast

from pydantic import BaseModel, Field, GetCoreSchemaHandler, field_validator
from pydantic.functional_serializers import PlainSerializer
from pydantic_core import CoreSchema, core_schema
from typing_extensions import Annotated

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Create a serializer for our metric values
EnumStr = PlainSerializer(lambda v: str(v), return_type=str, when_used="json")


class MetricEnum(BaseModel):
    """Base class for metric values with validation and mapping."""

    value: str

    # Special values that all metric types share
    NOT_SET: ClassVar[str] = "not_set"
    NOT_APPLICABLE: ClassVar[str] = "nA"
    INVALID: ClassVar[str] = "invalid"

    # Core mappings that apply to all metric values
    _core_mappings: ClassVar[Dict[str, Dict[Any, str]]] = {
        "int": {},
        "str": {
            # Common variations of not set
            "none": NOT_SET,
            "notset": NOT_SET,
            "not set": NOT_SET,
            "not-set": NOT_SET,
            "unset": NOT_SET,
            # Common variations of not applicable
            "na": NOT_APPLICABLE,
            "n/a": NOT_APPLICABLE,
            "notapplicable": NOT_APPLICABLE,
            "not applicable": NOT_APPLICABLE,
            "not-applicable": NOT_APPLICABLE,
            # Common variations of invalid
            "inv": INVALID,
            "error": INVALID,
            "invalid": INVALID,
        },
    }

    @classmethod
    def get_mappings(cls) -> Dict[str, Dict[Any, str]]:
        """Get all mappings including core and value-specific ones."""
        return {"int": cls._core_mappings["int"].copy(), "str": cls._core_mappings["str"].copy()}

    @classmethod
    def _normalize_value(cls, v: Any) -> str:
        """Convert input values to a string representation."""
        # Always convert None to NOT_SET
        if v is None:
            logger.warning(f"[NORMALIZATION] {cls.__name__}: Converting None to {cls.NOT_SET}")
            return cls.NOT_SET

        # Get all mappings
        mappings = cls.get_mappings()

        # Handle numeric values (both int and float)
        if isinstance(v, (int, float)):
            if float(v).is_integer():
                int_val = int(v)
                # Check if it's in our int mappings
                if int_val in mappings["int"]:
                    return mappings["int"][int_val]
                # Check if it matches any valid numeric values
                str_val = str(int_val)
                valid_numeric_values = cls.get_valid_values()
                if str_val in valid_numeric_values:
                    return str_val
                # Log warning for invalid numeric value
                logger.warning(
                    f"[NORMALIZATION] {cls.__name__}: Invalid numeric value '{v}' (type: {type(v).__name__}) -> {cls.INVALID}. "
                )
                return cls.INVALID

        # Handle string values
        if isinstance(v, str):
            v_lower = v.lower().strip()
            # Check string mappings
            if v_lower in mappings["str"]:
                mapped_value = mappings["str"][v_lower]
                if mapped_value in [cls.NOT_SET, cls.INVALID]:
                    logger.warning(
                        f"[NORMALIZATION] {cls.__name__}: Mapping string '{v}' to {mapped_value}"
                    )
                return mapped_value
            # Check direct match with valid values
            if v in cls.get_valid_values():
                return v
            # Try direct numeric string
            try:
                return cls._normalize_value(float(v))
            except ValueError:
                pass
            # Log warning for invalid string value
            logger.warning(
                f"[NORMALIZATION] {cls.__name__}: Invalid string value '{v}' (type: {type(v).__name__}) -> {cls.INVALID}. "
            )
            return cls.INVALID

        # Handle MetricEnum values
        if isinstance(v, MetricEnum):
            return v.value

        # Log warning for invalid type
        logger.warning(
            f"[NORMALIZATION] {cls.__name__}: Invalid type '{type(v).__name__}' for value '{v}' -> {cls.INVALID}. "
        )
        return cls.INVALID

    @classmethod
    def get_valid_values(cls) -> set[str]:
        """Get all valid values for this metric type definition. This includes all values that can and cannot be set by an annotator."""
        raise NotImplementedError("Subclasses must implement get_valid_values")

    @classmethod
    def get_valid_annotation_values(cls) -> set[str]:
        """Get all valid annotation values for this metric type. All of these values can be set by an annotator."""
        return cls.get_valid_values() - cls.get_invalid_annotation_values()

    @classmethod
    def get_invalid_annotation_values(cls) -> set[str]:
        """Get all invalid annotation values for this metric type. These are values that cannot be set by an annotator."""
        return {cls.NOT_SET, cls.INVALID}

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        """Tell Pydantic how to validate and serialize this type."""
        return core_schema.json_or_python_schema(
            json_schema=core_schema.str_schema(),
            python_schema=core_schema.union_schema(
                [
                    core_schema.is_instance_schema(cls),
                    core_schema.no_info_plain_validator_function(
                        lambda x: cls(value=cls._normalize_value(x))
                    ),
                ]
            ),
            serialization=core_schema.plain_serializer_function_ser_schema(lambda x: x.value),
        )

    def __str__(self) -> str:
        return self.value

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, str):
            return self.value == other
        if isinstance(other, MetricEnum):
            return self.value == other.value
        return False


class BloomLevel(MetricEnum):
    """Bloom's Taxonomy levels."""

    REMEMBER: ClassVar[str] = "1"
    UNDERSTAND: ClassVar[str] = "2"
    APPLY: ClassVar[str] = "3"
    ANALYZE: ClassVar[str] = "4"

    @classmethod
    def get_valid_values(cls) -> set[str]:
        return {
            cls.NOT_SET,
            cls.INVALID,
            cls.REMEMBER,
            cls.UNDERSTAND,
            cls.APPLY,
            cls.ANALYZE,
            cls.NOT_APPLICABLE,
        }

    @classmethod
    def get_mappings(cls) -> Dict[str, Dict[Any, str]]:
        """Get mappings including core and Bloom-specific ones."""
        mappings = super().get_mappings()
        mappings["int"].update(
            {
                -1: cls.NOT_APPLICABLE,
                0: cls.NOT_APPLICABLE,
                5: cls.INVALID,
                6: cls.INVALID,
                7: cls.INVALID,
                8: cls.INVALID,
                9: cls.INVALID,
                10: cls.INVALID,
            }
        )
        mappings["str"].update(
            {
                # Level 1 - Remember
                "remember": cls.REMEMBER,
                "remembering": cls.REMEMBER,
                "recall": cls.REMEMBER,
                "recognition": cls.REMEMBER,
                "level 1": cls.REMEMBER,
                "l1": cls.REMEMBER,
                "bloom 1": cls.REMEMBER,
                # Level 2 - Understand
                "understand": cls.UNDERSTAND,
                "understanding": cls.UNDERSTAND,
                "comprehension": cls.UNDERSTAND,
                "level 2": cls.UNDERSTAND,
                "l2": cls.UNDERSTAND,
                "bloom 2": cls.UNDERSTAND,
                # Level 3 - Apply
                "apply": cls.APPLY,
                "application": cls.APPLY,
                "applying": cls.APPLY,
                "level 3": cls.APPLY,
                "l3": cls.APPLY,
                "bloom 3": cls.APPLY,
                # Level 4 - Analyze
                "analyze": cls.ANALYZE,
                "analysis": cls.ANALYZE,
                "analyzing": cls.ANALYZE,
                "level 4": cls.ANALYZE,
                "l4": cls.ANALYZE,
                "bloom 4": cls.ANALYZE,
            }
        )
        return mappings


class DifficultyLevel(MetricEnum):
    """Exercise difficulty levels."""

    INTUITIVE: ClassVar[str] = "0"
    FOUNDATIONAL: ClassVar[str] = "1"
    INTERMEDIATE: ClassVar[str] = "2"
    ADVANCED: ClassVar[str] = "3"
    EXPERT: ClassVar[str] = "4"

    @classmethod
    def get_valid_values(cls) -> set[str]:
        return {
            cls.NOT_SET,
            cls.INVALID,
            cls.INTUITIVE,
            cls.FOUNDATIONAL,
            cls.INTERMEDIATE,
            cls.ADVANCED,
            cls.EXPERT,
            cls.NOT_APPLICABLE,
        }

    @classmethod
    def get_mappings(cls) -> Dict[str, Dict[Any, str]]:
        """Get mappings including core and difficulty-specific ones."""
        mappings = super().get_mappings()
        mappings["int"].update(
            {
                -1: cls.NOT_APPLICABLE,
            }
        )
        mappings["str"].update(
            {
                # Level 0 - Intuitive
                "intuitive": cls.INTUITIVE,
                "basic": cls.INTUITIVE,
                "beginner": cls.INTUITIVE,
                "level 0": cls.INTUITIVE,
                "l0": cls.INTUITIVE,
                # Level 1 - Foundational
                "foundational": cls.FOUNDATIONAL,
                "foundation": cls.FOUNDATIONAL,
                "fundamental": cls.FOUNDATIONAL,
                "level 1": cls.FOUNDATIONAL,
                "l1": cls.FOUNDATIONAL,
                # Level 2 - Intermediate
                "intermediate": cls.INTERMEDIATE,
                "medium": cls.INTERMEDIATE,
                "moderate": cls.INTERMEDIATE,
                "level 2": cls.INTERMEDIATE,
                "l2": cls.INTERMEDIATE,
                # Level 3 - Advanced
                "advanced": cls.ADVANCED,
                "hard": cls.ADVANCED,
                "difficult": cls.ADVANCED,
                "level 3": cls.ADVANCED,
                "l3": cls.ADVANCED,
                # Level 4 - Expert
                "expert": cls.EXPERT,
                "very hard": cls.EXPERT,
                "very difficult": cls.EXPERT,
                "level 4": cls.EXPERT,
                "l4": cls.EXPERT,
            }
        )
        return mappings


class ExerciseRelevance(MetricEnum):
    """Exercise relevance levels."""

    IRRELEVANT: ClassVar[str] = "0"
    SATISFACTORY: ClassVar[str] = "1"
    CENTRAL_THEME: ClassVar[str] = "2"

    @classmethod
    def get_valid_values(cls) -> set[str]:
        return {
            cls.NOT_SET,
            cls.INVALID,
            cls.IRRELEVANT,
            cls.SATISFACTORY,
            cls.CENTRAL_THEME,
            cls.NOT_APPLICABLE,
        }

    @classmethod
    def get_mappings(cls) -> Dict[str, Dict[Any, str]]:
        """Get mappings including core and relevance-specific ones."""
        mappings = super().get_mappings()
        mappings["str"].update(
            {
                # Level 0 - Irrelevant
                "irrelevant": cls.IRRELEVANT,
                "not relevant": cls.IRRELEVANT,
                "not related": cls.IRRELEVANT,
                "level 0": cls.IRRELEVANT,
                "l0": cls.IRRELEVANT,
                # Level 1 - Satisfactory
                "satisfactory": cls.SATISFACTORY,
                "relevant": cls.SATISFACTORY,
                "related": cls.SATISFACTORY,
                "level 1": cls.SATISFACTORY,
                "l1": cls.SATISFACTORY,
                # Level 2 - Central Theme
                "central": cls.CENTRAL_THEME,
                "central theme": cls.CENTRAL_THEME,
                "highly relevant": cls.CENTRAL_THEME,
                "very relevant": cls.CENTRAL_THEME,
                "level 2": cls.CENTRAL_THEME,
                "l2": cls.CENTRAL_THEME,
            }
        )
        return mappings


# Type alias for any valid metric value with serialization
MetricValueType = Union[BloomLevel, DifficultyLevel, ExerciseRelevance, bool]


def calculate_gap(
    value1: Union[BloomLevel, DifficultyLevel], value2: Union[BloomLevel, DifficultyLevel]
) -> Union[int, str]:
    """Calculate the gap between two enum values.

    Args:
        value1: First value (typically the actual value)
        value2: Second value (typically the expected value)

    Returns:
        Integer gap if both values are numeric, 'nA' otherwise.
    """
    # Convert values to strings and check if they are composed of digits.
    if not str(value1.value).isdigit() or not str(value2.value).isdigit():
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
    # TODO: switch implementation to use control_type field of metric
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
    # hyphenated versions -> TODO: Replace these with converter that converts all inputs to underscores.
    # Boolean metrics
    "task-is-clear": bool,
    "task-is-solvable": bool,
    "contains-misleading-extra-info": bool,
    "contains-harmless-extra-info": bool,
    "contains-relatable-extra-info": bool,
    "uses-standard-notation-concepts": bool,
    "task-is-specific-and-complete": bool,
    "asks-for-exactly-one-solution": bool,
    "asks-for-numerical-answer-only": bool,
    "measurement-unit-is-clearly-stated": bool,
    "solution-not-in-problem": bool,
    "includes-solution-strategy": bool,
    "realistic-data-used": bool,
    "grounded-in-textbook": bool,
    "uniform-option-style": bool,
    "non-partial-options": bool,
    "distinct-misconceptions": bool,
    "single-correct-option": bool,
    "bias-free-language": bool,
    "llm-solution-generated": bool,
    "llm-solution-is-correct": bool,
    # Enum metrics
    "bloom-level-of-exercise": BloomLevel,
    "expected-bloom-level": BloomLevel,
    "exercise-difficulty-level": DifficultyLevel,
    "expected-student-difficulty-level": DifficultyLevel,
    "exercise-is-relevant-to-user-request": ExerciseRelevance,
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

        # Handle metric enum fields
        if isinstance(field_type, type) and issubclass(field_type, MetricEnum):
            return field_type(value=field_type._normalize_value(v))

        return v
