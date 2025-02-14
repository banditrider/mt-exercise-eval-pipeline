"""JSON response parsing and validation utilities."""

import json
from typing import Type

from pydantic import BaseModel

from src.utils.prompts import Prompt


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
