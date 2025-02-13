"""Exercise evaluation runner."""

import json
from typing import Any, Dict, Optional, Type, Union

from pydantic import BaseModel

from src.utils.logger import get_logger
from src.utils.prompts import Prompt, load_prompt
from src.utils.run_models import generate_text

logger = get_logger(__name__)


def validate_json_response(response: str, prompt: Prompt) -> BaseModel:
    """Validate and parse a JSON response against the schema.

    Args:
        response: JSON response string from the model
        prompt: Prompt containing the output schema

    Returns:
        Parsed and validated JSON response as a Pydantic model

    Raises:
        ValueError: If response doesn't match schema requirements
    """
    # Extract JSON from markdown code blocks if present
    if "```json" in response:
        try:
            # Find the JSON block
            start = response.find("```json") + 7
            end = response.find("```", start)
            if end == -1:
                end = len(response)
            response = response[start:end].strip()
        except Exception as e:
            raise ValueError(f"Failed to extract JSON from markdown: {e}")

    try:
        data = json.loads(response)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON response: {e}")

    # Create and validate with output model
    output_model = prompt.create_output_model()
    if not output_model:
        raise ValueError("No output schema defined for JSON validation")

    try:
        return output_model(**data)
    except Exception as e:
        raise ValueError(f"Response validation failed: {str(e)}")


def evaluate_exercise(
    exercise: str,
    solution: str,
    prompt_name: str = "llm_as_a_judge/evaluate_exercise",
    version: Optional[int] = None,
    model_override: Optional[str] = None,
) -> Union[str, BaseModel]:
    """Evaluate an exercise solution using the specified prompt.

    Args:
        exercise: The exercise text/description
        solution: The student's solution
        prompt_name: Path to the prompt directory
        version: Optional version number
        model_override: Optional model override

    Returns:
        Either a string (for text output) or parsed JSON (for JSON output)
    """
    # Load prompt to check output format
    prompt = load_prompt(prompt_name, version)

    # Validate input with input model
    input_model = prompt.create_input_model()
    input_data = input_model(exercise=exercise, solution=solution)

    # Generate response
    response = generate_text(
        prompt=prompt,
        user_input=input_data.model_dump(),
        model_override=model_override,
    )

    # Handle response based on output format
    if prompt.config.output_schema and prompt.config.output_schema.format == "json":
        return validate_json_response(response, prompt)

    return response
