"""Exercise formatting utilities."""

from typing import Any, Dict

from src.utils.logger import get_logger

logger = get_logger(__name__)


def exercise_to_string(exercise: Dict[str, Any]) -> str:
    """Convert an exercise object to its string representation.

    Args:
        exercise: Exercise dictionary containing problem and optionally options

    Returns:
        Formatted string representation of the exercise

    Raises:
        ValueError: If exercise is missing required fields or has invalid format
    """
    # Validate required fields
    if not isinstance(exercise, dict):
        raise ValueError("Exercise must be a dictionary")

    if "problem" not in exercise:
        raise ValueError("Exercise must contain a 'problem' field")

    if "answer_type" not in exercise:
        raise ValueError("Exercise must contain an 'answer_type' field")

    # Get the problem text
    problem = exercise["problem"]

    # Handle different exercise types
    answer_type = exercise["answer_type"]

    if answer_type == "numerical":
        return problem
    elif answer_type == "radio_button":
        if "options" not in exercise:
            raise ValueError("Radio button exercise must contain 'options' field")

        options = exercise["options"]
        if not options:
            raise ValueError("Radio button exercise must have at least one option")

        # Format radio button exercise with problem and numbered options
        formatted_options = []
        for i, option in enumerate(options, 1):
            if "text" not in option:
                raise ValueError(f"Option {i} is missing 'text' field")
            formatted_options.append(f"## Option {i}\n{option['text']}")

        return f"{problem}\n\n" + "\n\n".join(formatted_options)
    else:
        raise ValueError(f"Unsupported answer type: {answer_type}")
