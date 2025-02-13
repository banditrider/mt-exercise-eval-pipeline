"""Exercise evaluation runner."""

import json
from typing import Any, Dict, Optional, Type, Union, cast

from src.utils.logger import get_logger
from src.utils.prompts import load_prompt
from src.utils.run_models import generate_text

logger = get_logger(__name__)


def validate_json_response(response: str, schema: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Validate and parse a JSON response against the schema.

    Args:
        response: JSON response string from the model
        schema: Parsed JSON schema from the prompt

    Returns:
        Parsed and validated JSON response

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

    # Check required fields
    missing_fields = [
        field for field, spec in schema.items() if spec["required"] and field not in data
    ]
    if missing_fields:
        raise ValueError(f"Missing required fields: {missing_fields}")

    # Check types
    type_mapping: Dict[str, Union[Type, tuple[Type, ...]]] = {
        "string": str,
        "number": (int, float),
        "boolean": bool,
        "string[]": list,
    }

    for field, value in data.items():
        if field not in schema:
            logger.warning(f"Extra field in response: {field}")
            continue

        expected_type = schema[field]["type"]
        if expected_type.endswith("[]"):
            # Array type validation
            if not isinstance(value, list):
                raise ValueError(f"Field {field} should be an array")
            item_type = type_mapping[expected_type[:-2]]
            if not all(isinstance(item, item_type) for item in value):
                type_name = (
                    cast(Type, item_type).__name__
                    if isinstance(item_type, type)
                    else item_type[0].__name__
                )
                raise ValueError(f"All items in {field} should be of type {type_name}")
        else:
            # Simple type validation
            expected_type_class = type_mapping[expected_type]
            if not isinstance(value, expected_type_class):
                type_name = (
                    cast(Type, expected_type_class).__name__
                    if isinstance(expected_type_class, type)
                    else expected_type_class[0].__name__
                )
                raise ValueError(
                    f"Field {field} should be of type {expected_type} "
                    f"but got {type(value).__name__}"
                )

    return data


def evaluate_exercise(
    exercise: str,
    solution: str,
    prompt_name: str = "llm_as_a_judge/evaluate_exercise",
    version: Optional[int] = None,
    model_override: Optional[str] = None,
) -> Any:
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

    # Generate response
    response = generate_text(
        prompt=prompt,
        user_input={"exercise": exercise, "solution": solution},
        model_override=model_override,
    )

    # Handle response based on output format
    if prompt.config.output and prompt.config.output.format == "json":
        schema = prompt.config.output.parse_json_schema()
        return validate_json_response(response, schema)

    return response
