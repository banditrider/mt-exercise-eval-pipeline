from datetime import datetime
from typing import Any, List, Literal, Optional, Union
from uuid import UUID

from pydantic import BaseModel, Field

# --- History Models ---


class HistoryContent(BaseModel):
    """
    Represents detailed textual content accompanied by a UUID.
    """

    text: str = Field(..., description="The textual content.")
    uuid: Optional[UUID] = Field(None, description="Unique identifier for the content.")

    class Config:
        extra = "allow"


class HistoryEntry(BaseModel):
    """
    A single history event before or after an exercise.
    """

    timestamp: datetime = Field(..., description="Timestamp for the history entry.")
    loginid: int = Field(..., description="User's login id.")
    chatid: Optional[str] = Field("", description="Chat id associated with the history entry.")
    requestid: Optional[str] = Field(None, description="Request identifier.")
    repid: Optional[str] = Field(None, description="Repetition id for this message.")
    direction: str = Field(..., description="Message direction: 'incoming' or 'outgoing'.")
    type: str = Field(..., description="Type of content (e.g., 'content').")
    # The content field can be a plain string, an object with text and uuid, or even a list (as seen in some entries)
    content: Union[str, HistoryContent, List[Any]] = Field(
        ...,
        description="The main content of the history entry. Can be a simple string, an object, or a list.",
    )
    content_type: Optional[str] = Field(
        None, description="Optional additional type details for the content."
    )

    class Config:
        extra = "allow"


# --- Exercise Models ---


class ExerciseBase(BaseModel):
    """
    Base model for an exercise.
    """

    uuid: UUID = Field(..., description="Unique identifier for the exercise.")
    problem: str = Field(..., description="The problem statement for the exercise.")

    class Config:
        extra = "allow"


class NumericalAnswer(BaseModel):
    """
    Schema for the numerical answer embedded in an exercise.
    """

    value: float = Field(..., description="The expected numerical answer value.")
    unit: str = Field(..., description="Unit of the value (e.g., Nm, J).")
    tolerance: float = Field(..., description="Allowed tolerance in the numerical answer.")

    class Config:
        extra = "allow"


class NumericalExercise(ExerciseBase):
    """
    Exercise schema for numerical questions.
    """

    answer_type: Literal["numerical"] = Field(..., description="Indicates a numerical exercise.")
    answer: NumericalAnswer = Field(..., description="Details about the numerical answer.")


class ExerciseOption(BaseModel):
    """
    Represents a single option for a radio-button (multiple choice) exercise.
    """

    uuid: UUID = Field(..., description="Unique identifier for the option.")
    text: str = Field(..., description="Text displayed for this option.")
    is_correct: bool = Field(
        ..., description="Indicator whether this option is the correct answer."
    )

    class Config:
        extra = "allow"


class RadiobuttonExercise(ExerciseBase):
    """
    Exercise schema for radio-button (multiple choice) questions.
    """

    answer_type: Literal["radio_button"] = Field(
        ..., description="Indicates a radio-button exercise."
    )
    options: List[ExerciseOption] = Field(
        ..., description="List of answer options for the exercise."
    )


# --- Solution Models ---


class SolutionBase(BaseModel):
    """
    Base model for exercise solutions.
    """

    class Config:
        extra = "allow"


class NumericalSolution(SolutionBase):
    """
    Schema for numerical solutions.
    """

    type: Literal["numerical"] = Field(..., description="Indicates a numerical solution.")
    value: float = Field(..., description="The numerical result.")
    unit: str = Field(..., description="Unit of the numerical result.")
    tolerance: float = Field(..., description="Allowed tolerance for the solution.")
    reasoning: Optional[str] = Field(
        None, description="Optional explanation or reasoning behind the solution."
    )


class RadiobuttonSolution(SolutionBase):
    """
    Schema for radio-button (multiple choice) solutions.
    """

    type: Literal["radio_button"] = Field(..., description="Indicates a radio-button solution.")
    selected_option: str = Field(..., description="The text of the selected option.")
    option_reasoning: Optional[str] = Field(
        None, description="Optional explanation for why this option was chosen."
    )
    exercise_reasoning: Optional[str] = Field(
        None, description="Optional additional reasoning for the overall exercise."
    )


# --- Dataset Entry Model ---


class DatasetEntry(BaseModel):
    """
    Represents a full exercise entry with its metadata, exercise details, solution, and conversation histories.
    """

    exercise_uuid: UUID = Field(..., description="Unique identifier for the exercise entry.")
    student_id: str = Field(
        ..., description="Identifier for the student; may include date/id information."
    )
    forced_choice_with: Optional[UUID] = Field(
        None,
        description="UUID of a related exercise if the exercise was presented as a forced choice.",
    )
    chosen: bool = Field(..., description="Indicates whether the student chose this exercise.")
    exercise: Union[NumericalExercise, RadiobuttonExercise] = Field(
        ..., description="Details of the exercise, which varies based on the answer type."
    )
    solution: Union[NumericalSolution, RadiobuttonSolution] = Field(
        None, description="The solution provided, conforming to the exercise type."
    )
    pre_exercise_history: List[HistoryEntry] = Field(
        ..., description="List of conversation history events before the exercise was presented."
    )
    post_exercise_history: List[HistoryEntry] = Field(
        ..., description="List of conversation history events after the exercise was completed."
    )

    class Config:
        extra = "allow"
