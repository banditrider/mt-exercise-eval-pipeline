"""Schema definitions for human annotations."""

from datetime import datetime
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


class MetricsAnnotation(BaseModel):
    """Model for exercise metric annotations."""

    # Checkbox metrics (boolean)
    task_is_clear: bool = Field(
        default=False,
        description="Indicates whether the task is formulated clearly so that the student can unambiguously understand what problem needs to be solved and what the solution should look like.",
    )
    task_is_solvable: bool = Field(
        default=False,
        description="Determines if the exercise is solvable with the given information. The problem must provide sufficient, non-conflicting information to arrive at one answer.",
    )
    contains_misleading_extra_info: bool = Field(
        default=False,
        description="Evaluates whether the problem contains extra information that contradicts or conflicts with the necessary data, rendering the exercise unsolvable or ambiguous.",
    )
    contains_harmless_extra_info: bool = Field(
        default=False,
        description="Checks if the problem includes additional information that, while not necessary for solving the problem, does not mislead or confuse the solver.",
    )
    contains_relatable_extra_info: bool = Field(
        default=False,
        description="Determines whether the additional information ties the problem to common, real-life experiences that motivate undergraduate students to apply physics principles.",
    )
    uses_standard_notation_concepts: bool = Field(
        default=False,
        description="Assesses whether the problem uses standard physics notation and foundational concepts as taught in US undergraduate courses.",
    )
    task_is_specific_and_complete: bool = Field(
        default=False,
        description="Indicates whether the task contains all relevant information required to solve the problem, including necessary variables, units, descriptions, assumptions, and boundary conditions.",
    )
    asks_for_exactly_one_solution: bool = Field(
        default=False,
        description="Determines whether the problem is structured to yield only one valid solution under realistic physics constraints.",
    )
    asks_for_numerical_answer_only: bool = Field(
        default=False,
        description="Checks whether the problem requires an answer that is a numerical value only.",
    )
    measurement_unit_is_clearly_stated: bool = Field(
        default=False,
        description="Ensures that the problem explicitly states the measurement unit for the solution, either in full text or via a standard symbol.",
    )
    solution_not_in_problem: bool = Field(
        default=False,
        description="Verifies that the problem statement does not reveal the final answer or include a complete solution path.",
    )
    includes_solution_strategy: bool = Field(
        default=False,
        description="Checks if the problem statement includes a high-level outline of the approach without giving away detailed calculation steps.",
    )
    realistic_data_used: bool = Field(
        default=False,
        description="Evaluates whether numerical values used in the problem are realistic within real-world scenarios.",
    )
    grounded_in_textbook: bool = Field(
        default=False,
        description="Assesses whether the problem reflects topics and problem styles from the standard US undergraduate Physics Curriculum.",
    )
    uniform_option_style: bool = Field(
        default=False,
        description="Ensures that all answer options in a multiple-choice question are similar in word count, structure, and tone.",
    )
    non_partial_options: bool = Field(
        default=False,
        description="Checks that each option in a multiple-choice question is either fully correct or fully incorrect.",
    )
    distinct_misconceptions: bool = Field(
        default=False,
        description="Ensures that each incorrect option in a multiple-choice question represents a different common error or misunderstanding.",
    )
    single_correct_option: bool = Field(
        default=False,
        description="Verifies that in a multiple-choice question, there is exactly one option that is clearly correct.",
    )
    bias_free_language: bool = Field(
        default=False,
        description="Evaluates the language used in the problem for gender neutrality, cultural sensitivity, and avoidance of crass stereotypes.",
    )
    llm_solution_generated: bool = Field(
        default=False,
        description="Indicates whether the LLM has generated a solution for this exercise.",
    )
    llm_solution_is_correct: bool = Field(
        default=False,
        description="The LLM has arrived at the correct solution by correctly identifying the final answer.",
    )

    # Select metrics (enums)
    bloom_level_of_exercise: BloomLevel = Field(
        default=BloomLevel.NOT_SET,
        description="Levels based on cognitive demand from Remember (1) to Analyze (4).",
    )
    expected_bloom_level: BloomLevel = Field(
        default=BloomLevel.NOT_SET,
        description="Based on the full conversation context and the user's prompt, determine the Bloom level that best matches the desired cognitive demand.",
    )
    exercise_difficulty_level: DifficultyLevel = Field(
        default=DifficultyLevel.NOT_SET,
        description="Difficulty for an undergraduate student enrolled in an introductory physics course to solve the problem.",
    )
    expected_student_difficulty_level: DifficultyLevel = Field(
        default=DifficultyLevel.NOT_SET,
        description="Based on the full conversation context and the user's prompt, determine the appropriate difficulty level for the exercise.",
    )
    exercise_is_relevant_to_user_request: ExerciseRelevance = Field(
        default=ExerciseRelevance.NOT_SET,
        description="Evaluates if the exercise accurately reflects the user's request.",
    )

    # Automated metrics (not directly set by human annotations)
    cognitive_demand_gap: Union[int, str] = Field(
        default="nA",
        description="The difference between bloom_level_of_exercise and expected_bloom_level. Returns 'nA' if either value is not applicable or not set.",
    )
    difficulty_gap: Union[int, str] = Field(
        default="nA",
        description="The difference between exercise_difficulty_level and expected_student_difficulty_level. Returns 'nA' if either value is not applicable or not set.",
    )

    @validator("*", pre=True)
    def convert_integer_bool(cls, v):
        """Convert integer 1/0 to boolean for boolean fields."""
        if isinstance(v, int) and v in (0, 1):
            return bool(v)
        return v

    @validator("cognitive_demand_gap", "difficulty_gap", pre=True)
    def validate_gaps(cls, v):
        """Validate gap values to ensure they are either integers or 'nA'."""
        if isinstance(v, str) and v == "nA":
            return v
        try:
            return int(v)
        except (ValueError, TypeError):
            raise ValueError("Gap values must be either integers or 'nA'")

    def calculate_gaps(self) -> None:
        """Calculate gap values based on the current field values."""
        # Calculate cognitive demand gap
        if self.bloom_level_of_exercise in [
            BloomLevel.NOT_SET,
            BloomLevel.NOT_APPLICABLE,
        ] or self.expected_bloom_level in [BloomLevel.NOT_SET, BloomLevel.NOT_APPLICABLE]:
            self.cognitive_demand_gap = "nA"
        else:
            self.cognitive_demand_gap = int(self.bloom_level_of_exercise.value) - int(
                self.expected_bloom_level.value
            )

        # Calculate difficulty gap
        if self.exercise_difficulty_level in [
            DifficultyLevel.NOT_SET,
            DifficultyLevel.NOT_APPLICABLE,
        ] or self.expected_student_difficulty_level in [
            DifficultyLevel.NOT_SET,
            DifficultyLevel.NOT_APPLICABLE,
        ]:
            self.difficulty_gap = "nA"
        else:
            self.difficulty_gap = int(self.exercise_difficulty_level.value) - int(
                self.expected_student_difficulty_level.value
            )

    class Config:
        """Pydantic model configuration."""

        validate_assignment = True  # Enable validation on assignment
        alias_generator = lambda s: s.replace("_", "-")  # Convert snake_case to kebab-case
        populate_by_name = True  # Allow both snake_case and kebab-case

    def __init__(self, **data):
        """Initialize the model and calculate gaps."""
        super().__init__(**data)
        self.calculate_gaps()


class ExerciseAnnotation(BaseModel):
    """Model for a single exercise annotation."""

    metrics: MetricsAnnotation
    quickNotes: str = Field(default="")
    isCompleted: bool = Field(default=False)
    last_updated: datetime


class HumanAnnotations(BaseModel):
    """Root model for human annotations."""

    annotations: Dict[str, ExerciseAnnotation] = Field(
        description="Exercise ID to annotation mapping"
    )

    class Config:
        """Pydantic model configuration."""

        json_encoders = {datetime: lambda v: v.isoformat()}
