from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Union
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from src.schemas.base_schema import UUIDSerializerMixin


class MissingAttributeError(ValueError):
    """Error raised when a required dataset attribute is missing.

    This error is used to indicate that a metric requires a dataset property
    that is either None or not present in the dataset entry.
    """

    def __init__(self, property_name: str, message: Optional[str] = None):
        self.property_name = property_name
        self.message = message or f"Required dataset property '{property_name}' is missing or None"
        super().__init__(self.message)


# --- History Models ---


class HistoryContent(UUIDSerializerMixin):
    """
    Represents detailed textual content accompanied by a UUID.
    """

    text: str = Field(..., description="The textual content.")
    uuid: Optional[UUID] = Field(None, description="Unique identifier for the content.")

    class Config:
        extra = "allow"


class HistoryEntry(UUIDSerializerMixin):
    """
    A single history event before or after an exercise.
    """

    timestamp: datetime = Field(..., description="Timestamp for the history entry.")
    loginid: int = Field(..., description="User's login id.")
    direction: str = Field(..., description="Message direction: 'incoming' or 'outgoing'.")
    type: str = Field(..., description="Type of content (e.g., 'content').")
    content: Union[str, Dict[str, Any], List[Any]] = Field(
        ...,
        description="The main content of the history entry. Can be a string, dictionary, or list.",
    )

    # Optional fields with None as default
    chatid: Optional[str] = Field(None, description="Chat id associated with the history entry.")
    requestid: Optional[str] = Field(None, description="Request identifier.")
    repid: Optional[str] = Field(None, description="Repetition id for this message.")
    content_type: Optional[str] = Field(
        None, description="Optional additional type details for the content."
    )
    message_id: Optional[str] = Field(None, description="Message identifier.")
    latency: Optional[float] = Field(None, description="Message latency in seconds.")
    initiator: Optional[str] = Field(None, description="Who initiated the message.")

    class Config:
        extra = "allow"  # Allow additional fields we haven't explicitly defined

    def to_string(self) -> str:
        """Convert the history entry to a string representation.

        Returns:
            A formatted string representation of the history entry
        """
        # Get the content as string
        if isinstance(self.content, str):
            content_str = self.content
        elif isinstance(self.content, (dict, list)):
            # For structured content, try to get the text/content field if it exists
            if isinstance(self.content, dict) and "text" in self.content:
                content_str = self.content["text"]
            else:
                content_str = str(self.content)
        else:
            content_str = str(self.content)

        # Format based on direction
        speaker = "Student" if self.direction == "incoming" else "Assistant"
        return f"[{speaker} Message]:\n{content_str}"


class ChatHistory(UUIDSerializerMixin):
    """
    Represents a sequence of chat history entries with methods for string conversion.
    """

    entries: List[HistoryEntry] = Field(
        default_factory=list, description="List of chat history entries in chronological order."
    )

    def to_string(self) -> str:
        """Convert the chat history to a string representation.

        Returns:
            A formatted string containing all history entries in chronological order
        """
        if not self.entries:
            return ""

        # Convert each entry to string and join with newlines
        return "\n\n".join(entry.to_string() for entry in self.entries)

    @classmethod
    def from_list(cls, entries: List[HistoryEntry]) -> "ChatHistory":
        """Create a ChatHistory instance from a list of HistoryEntry objects.

        Args:
            entries: List of HistoryEntry objects

        Returns:
            New ChatHistory instance containing the entries
        """
        return cls(entries=entries)

    def __len__(self) -> int:
        """Get the number of entries in the history."""
        return len(self.entries)

    def __iter__(self):
        """Iterate over history entries."""
        return iter(self.entries)

    def __getitem__(self, idx: int) -> HistoryEntry:
        """Get an entry by index."""
        return self.entries[idx]


# --- Exercise Models ---


class ExerciseBase(UUIDSerializerMixin):
    """
    Base model for an exercise.
    """

    uuid: UUID = Field(..., description="Unique identifier for the exercise.")
    problem: str = Field(..., description="The problem statement for the exercise.")

    class Config:
        extra = "allow"


class NumericalAnswer(UUIDSerializerMixin):
    """
    Schema for the numerical answer embedded in an exercise.
    """

    value: float = Field(..., description="The expected numerical answer value.")
    unit: Optional[str] = Field(None, description="Unit of the value (e.g., Nm, J).")
    tolerance: Optional[float] = Field(
        None, description="Allowed tolerance in the numerical answer."
    )

    class Config:
        extra = "allow"


class NumericalExercise(ExerciseBase):
    """
    Exercise schema for numerical questions.
    """

    answer_type: Literal["numerical"] = Field(..., description="Indicates a numerical exercise.")
    answer: Optional[NumericalAnswer] = Field(
        None, description="Details about the numerical answer."
    )

    def to_string(self) -> str:
        """Convert the numerical exercise to its string representation.

        Returns:
            Formatted string representation of the exercise
        """
        return self.problem


class ExerciseOption(UUIDSerializerMixin):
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

    def to_string(self) -> str:
        """Convert the radio button exercise to its string representation.

        Returns:
            Formatted string representation of the exercise with numbered options
        """
        formatted_options = []
        for i, option in enumerate(self.options, 1):
            formatted_options.append(f"[Option {i}]\n{option.text}")

        return f"{self.problem}\n\n" + "\n\n".join(formatted_options)


# --- Solution Models ---


class SolutionBase(UUIDSerializerMixin):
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
    unit: Optional[str] = Field(None, description="Unit of the numerical result.")
    tolerance: float = Field(..., description="Allowed tolerance for the solution.")
    reasoning: Optional[str] = Field(
        None, description="Optional explanation or reasoning behind the solution."
    )

    def to_string(self) -> str:
        """Convert the numerical solution to a string representation.

        Returns:
            Formatted string representation of the solution
        """
        unit_str = f" {self.unit}" if self.unit else "(no unit provided)"
        return f"Final solution: {self.value}{unit_str} (permitted tolerance: {self.tolerance})"


class RadiobuttonSolution(SolutionBase):
    """
    Schema for radio-button (multiple choice) solutions.
    """

    type: Literal["radio_button"] = Field(..., description="Indicates a radio-button solution.")
    selected_option: Optional[str] = Field(None, description="The text of the selected option.")
    option_reasoning: Optional[str] = Field(
        None, description="Optional explanation for why this option was chosen."
    )
    exercise_reasoning: Optional[str] = Field(
        None, description="Optional additional reasoning for the overall exercise."
    )

    def to_string(self) -> str:
        """Convert the radio button solution to a string representation.

        Returns:
            The selected option text or empty string if none selected
        """
        return self.selected_option if self.selected_option else "(no solution provided)"


# --- Dataset Models ---


class Dataset(UUIDSerializerMixin):
    """
    Represents a collection of exercise entries.
    """

    entries: List["DatasetEntry"] = Field(
        default_factory=list, description="List of exercise entries in the dataset"
    )

    @classmethod
    def load(cls) -> "Dataset":
        """Load and parse the entire dataset.

        Returns:
            Dataset object containing all entries

        Raises:
            FileNotFoundError: If the dataset file is not found
            JSONDecodeError: If the dataset file contains invalid JSON
        """
        import json

        from src.utils.paths import get_dataset_path

        dataset_path = get_dataset_path()
        with open(dataset_path, "r") as f:
            data = json.load(f)

        return cls(entries=[DatasetEntry.parse_obj(entry) for entry in data])

    def get_exercise_by_id(self, exercise_id: Union[str, UUID]) -> Optional["DatasetEntry"]:
        """Get a specific exercise entry by its ID.

        Args:
            exercise_id: The ID of the exercise to find, can be string or UUID

        Returns:
            The matching DatasetEntry if found, None otherwise
        """
        if isinstance(exercise_id, str):
            exercise_id = UUID(exercise_id)

        for entry in self.entries:
            if entry.exercise_id == exercise_id:
                return entry
        return None

    def get_exercises_by_answer_type(self, answer_type: str) -> List["DatasetEntry"]:
        """Get all exercises of a specific answer type.

        Args:
            answer_type: The answer type to filter by (e.g. 'numerical' or 'radio_button')

        Returns:
            List of DatasetEntry objects with matching answer type
        """
        return [entry for entry in self.entries if entry.exercise.answer_type == answer_type]

    def get_exercise_answer_types(self) -> Dict[str, str]:
        """Get a mapping of exercise IDs to their answer types.

        Returns:
            Dictionary mapping exercise IDs to answer types
        """
        return {str(entry.exercise_id): entry.exercise.answer_type for entry in self.entries}

    def __len__(self) -> int:
        """Get the number of entries in the dataset."""
        return len(self.entries)

    def __iter__(self):
        """Iterate over dataset entries."""
        return iter(self.entries)

    def __getitem__(self, idx: int) -> "DatasetEntry":
        """Get an entry by index."""
        return self.entries[idx]


class DatasetEntry(UUIDSerializerMixin):
    """
    Represents a full exercise entry with its metadata, exercise details, solution, and conversation histories.
    """

    exercise_id: UUID = Field(
        ...,
        description="Unique identifier for the exercise entry.",
        alias="exercise_uuid",  # Map exercise_uuid in data to exercise_id in model
    )
    student_id: str = Field(
        ..., description="Identifier for the student; may include date/id information."
    )
    forced_choice_with: Optional[UUID] = Field(
        None,
        description="UUID of a related exercise if the exercise was presented as a forced choice.",
    )
    chosen: bool = Field(..., description="Indicates whether the student chose this exercise.")
    exercise: Union[NumericalExercise, RadiobuttonExercise] = Field(
        ...,
        description="Details of the exercise, which varies based on the answer type.",
        discriminator="answer_type",
    )
    solution: Optional[Union[NumericalSolution, RadiobuttonSolution]] = Field(
        None,
        description="The solution provided, conforming to the exercise type.",
        discriminator="type",
    )
    pre_exercise_history: ChatHistory = Field(
        default_factory=ChatHistory,
        description="Chat history before the exercise was presented.",
    )
    post_exercise_history: ChatHistory = Field(
        default_factory=ChatHistory,
        description="Chat history after the exercise was completed.",
    )

    class Config:
        extra = "allow"
        populate_by_name = True  # Allow both alias and model field names to be used

    @model_validator(mode="before")
    def convert_history_lists(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        """Convert history lists to ChatHistory objects during validation."""
        # Convert pre_exercise_history if it's a list
        pre_history = values.get("pre_exercise_history", [])
        if isinstance(pre_history, list):
            values["pre_exercise_history"] = ChatHistory.from_list(
                [
                    HistoryEntry(**entry) if not isinstance(entry, HistoryEntry) else entry
                    for entry in pre_history
                ]
            )

        # Convert post_exercise_history if it's a list
        post_history = values.get("post_exercise_history", [])
        if isinstance(post_history, list):
            values["post_exercise_history"] = ChatHistory.from_list(
                [
                    HistoryEntry(**entry) if not isinstance(entry, HistoryEntry) else entry
                    for entry in post_history
                ]
            )

        return values

    @model_validator(mode="after")
    def validate_solution_type(self) -> "DatasetEntry":
        """Validate that the solution type matches the exercise type."""
        if self.solution is not None and self.exercise is not None:
            exercise_type = self.exercise.answer_type
            solution_type = self.solution.type
            if exercise_type == "numerical" and solution_type != "numerical":
                raise ValueError("Solution type must match exercise type (numerical)")
            if exercise_type == "radio_button" and solution_type != "radio_button":
                raise ValueError("Solution type must match exercise type (radio_button)")
        return self

    def get_property(self, property_path: str) -> Any:
        """Get a property from the dataset entry using dot notation.

        Args:
            property_path: Path to the property using dot notation (e.g. 'exercise.answer_type' or 'solution.value')

        Returns:
            The value of the property if found, None if any part of the path is None

        Raises:
            AttributeError: If the property path is invalid
        """
        value = self
        for part in property_path.split("."):
            if value is None:
                return None
            try:
                value = getattr(value, part)
            except AttributeError:
                try:
                    value = value[part] if isinstance(value, dict) else None
                except (KeyError, TypeError):
                    raise AttributeError(f"Invalid property path: {property_path}")
        return value

    def to_string(self) -> str:
        """Convert this exercise entry to a string representation.

        Returns:
            String representation of the exercise
        """
        return self.exercise.to_string()

    def get_answer_value(self) -> Optional[Union[float, str]]:
        """Get the answer value for this exercise.

        Returns:
            For numerical exercises: the numerical answer value
            For radio button exercises: the correct option text
            None if no answer is available
        """
        if self.exercise.answer_type == "numerical":
            return self.exercise.answer.value
        elif self.exercise.answer_type == "radio_button":
            for option in self.exercise.options:
                if option.is_correct:
                    return option.text
        return None
