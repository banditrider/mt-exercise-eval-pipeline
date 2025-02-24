"""JSON response parsing and validation utilities."""

import json
from typing import Any, Dict, Optional, Type, Union

from pydantic import BaseModel  # type: ignore

from src.schemas.prompt_schema import Prompt
from src.utils.logger import get_logger


def validate_json_response(response: str, prompt: Prompt) -> BaseModel:
    """Validate and parse a JSON response against the schema.

    Args:
        response: JSON response string from the model
        prompt: Prompt containing the output schema

    Returns:
        Parsed and validated JSON response as a Pydantic model

    Raises:
        ValueError: If no output schema is defined for JSON validation
    """
    # Get output model from prompt
    output_model = prompt.create_output_model()
    if not output_model:
        raise ValueError("No output schema defined for JSON validation")

    return validate_json_response_with_schema(response, output_model)


def validate_json_response_with_schema(response: str, schema: Type[BaseModel]) -> BaseModel:
    """Validate and parse a JSON response against the schema.

    Args:
        response: JSON response string from the model
        schema: Schema to validate against

    Returns:
        Parsed and validated JSON response as a Pydantic model

    Raises:
        ValueError: If no valid JSON is found in the response
        ValueError: If JSON response could not be paresed into json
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
        raise ValueError(f"Could not parse response as JSON: {e}")

    try:
        return schema(**data)
    except Exception as e:
        raise ValueError(f"Response validation failed: {str(e)}")
