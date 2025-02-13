"""Integration tests using real configuration and API calls."""

import os
from typing import Generator

import pytest

from src.config import config
from src.utils.run_models import run_prompt


@pytest.mark.integration
def test_real_config_loads(real_config: Generator[None, None, None]) -> None:
    """Test that the real configuration loads correctly."""
    # This will use the actual config.yaml and .env files
    assert config.project.name == "Exercise Evaluation Framework"
    assert os.getenv("AZURE_OPENAI_API_KEY")  # Should contain the real API key from .env
    assert os.getenv("AZURE_OPENAI_ENDPOINT")  # Should contain the endpoint from .env


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("AZURE_OPENAI_API_KEY"),
    reason="Azure OpenAI API key not configured",
)
def test_openai_api_connection(real_config: Generator[None, None, None]) -> None:
    """Test that we can connect to the OpenAI API."""
    # This test will be skipped if the API key isn't properly configured
    assert os.getenv("AZURE_OPENAI_API_KEY")
    assert os.getenv("AZURE_OPENAI_ENDPOINT")

    # Here you could make an actual API call
    # For example:
    # response = call_openai_api("Hello, world!")
    # assert response.status == 200


@pytest.fixture
def example_exercise() -> str:
    """Example exercise for testing."""
    return """Write a function that calculates the factorial of a number recursively.
    The function should handle positive integers and return the factorial value."""


@pytest.fixture
def example_solution() -> str:
    """Example solution for testing."""
    return """def factorial(n):
    if n < 0:
        raise ValueError("Factorial is not defined for negative numbers")
    if n == 0 or n == 1:
        return 1
    return n * factorial(n - 1)"""


@pytest.mark.integration
def test_text_prompt_evaluation(
    example_exercise: str, example_solution: str, real_config: None
) -> None:
    """Test evaluation using the text output prompt (v001)."""
    # Run the model with the text prompt
    response = run_prompt(
        prompt_name="llm_as_a_judge/examples",
        version=1,
        prompt_inputs={
            "exercise": example_exercise,
            "solution": example_solution,
        },
    )

    # Basic validation of the text response
    assert isinstance(response, str)
    assert len(response) > 0
    # The response should mention key aspects of the solution
    assert any(
        keyword in response.lower()
        for keyword in ["recursive", "factorial", "handle", "negative", "correct"]
    )


@pytest.mark.integration
def test_json_prompt_evaluation(
    example_exercise: str, example_solution: str, real_config: None
) -> None:
    """Test evaluation using the JSON output prompt (v002)."""
    # Run the model with the JSON prompt
    response = run_prompt(
        prompt_name="llm_as_a_judge/examples",
        version=2,
        prompt_inputs={
            "exercise": example_exercise,
            "solution": example_solution,
        },
    )

    # Parse and validate the JSON response
    from src.run_eval import validate_json_response
    from src.utils.prompts import load_prompt

    # Load the prompt to get its schema
    prompt = load_prompt("llm_as_a_judge/examples", version=2)
    schema = prompt.config.output.parse_json_schema()

    # Validate the response against the schema
    result = validate_json_response(response, schema)

    # Validate the structure and content
    assert isinstance(result["score"], (int, float))
    assert 0 <= result["score"] <= 10
    assert isinstance(result["feedback"], str)
    assert len(result["feedback"]) > 0

    # Optional fields validation
    if "errors" in result:
        assert isinstance(result["errors"], list)
        assert all(isinstance(error, str) for error in result["errors"])

    if "suggestions" in result:
        assert isinstance(result["suggestions"], list)
        assert all(isinstance(suggestion, str) for suggestion in result["suggestions"])


@pytest.mark.integration
def test_prompt_with_invalid_solution(example_exercise: str, real_config: None) -> None:
    """Test evaluation with an invalid solution to ensure proper feedback."""
    invalid_solution = """def factorial(n)
    # Missing implementation
    pass"""

    # Test with JSON prompt for structured feedback
    response = run_prompt(
        prompt_name="llm_as_a_judge/examples",
        version=2,
        prompt_inputs={
            "exercise": example_exercise,
            "solution": invalid_solution,
        },
    )

    # Parse and validate the response
    from src.run_eval import validate_json_response
    from src.utils.prompts import load_prompt

    prompt = load_prompt("llm_as_a_judge/examples", version=2)
    schema = prompt.config.output.parse_json_schema()
    result = validate_json_response(response, schema)

    # Validate that the feedback reflects the solution's issues
    assert result["score"] < 5  # Score should be low for invalid solution
    assert len(result["feedback"]) > 0
    assert "errors" in result  # Should have some errors listed
    assert len(result["errors"]) > 0  # Should have at least one error
