"""Tests for model running functionality."""

import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Configure pytest-asyncio to use "function" scope
pytestmark = pytest.mark.asyncio

from src.schemas.prompt_schema import (
    InputSchemaDefinition,
    OutputSchemaDefinition,
    Prompt,
    PromptConfig,
    PromptParameters,
    SchemaFieldDefinition,
)
from src.utils.run_models import generate_text, run_prompt


@pytest.fixture
def mock_model() -> AsyncMock:
    """Create a mock model that returns a fixed response."""
    mock = AsyncMock()
    mock_response = {
        "reasoning": "Detailed reasoning about the factorial implementation",
        "rating": 8,
        "reason": "Good implementation with proper recursion",
    }
    mock.ainvoke.return_value.content = json.dumps(mock_response)
    # Mock structured output
    mock_structured = AsyncMock()
    mock_structured.ainvoke.return_value = mock_response
    mock.with_structured_output.return_value = mock_structured
    return mock


@pytest.fixture
def mock_azure_model(mock_model: AsyncMock) -> AsyncMock:
    """Mock the get_azure_model function."""
    with patch("src.utils.run_models.get_azure_model", return_value=mock_model) as mock_get:
        yield mock_get


@pytest.mark.asyncio
async def test_run_prompt_with_parameters(
    mock_azure_model: AsyncMock,
    mock_model: AsyncMock,
) -> None:
    """Test running a prompt with various parameter configurations."""

    # Test with prompt parameters
    async def async_response():
        response = AsyncMock()
        response.content = json.dumps(
            {
                "reasoning": "Detailed reasoning about the factorial implementation",
                "rating": 8,
                "reason": "Good implementation with proper recursion",
            }
        )
        return response

    mock_model.ainvoke = AsyncMock(return_value=await async_response())

    response = await run_prompt(
        prompt_name="llm_as_a_judge/exercise_only_categorical",
        prompt_inputs={
            "exercise": "Write a factorial function",
            "metric_short_title": "Task Is Clear",
            "metric_rating_guidelines": "1: This is the case\n0: Student does not clearly know what they have to do.",
            "metric_examples": "Example 1",
            "metric_rating_clarifications": "Guidelines",
        },
        version=1,
    )
    assert response.reasoning == "Detailed reasoning about the factorial implementation"
    assert response.rating == 8
    assert response.reason == "Good implementation with proper recursion"
    mock_azure_model.assert_called_with(
        model_name="gpt-4o-mini", disable_streaming=True, max_tokens=4000, temperature=0.2
    )

    # Test with parameter overrides
    response = await run_prompt(
        prompt_name="llm_as_a_judge/exercise_only_categorical",
        prompt_inputs={
            "exercise": "Write a factorial function",
            "metric_short_title": "Task Is Clear",
            "metric_rating_guidelines": "1: This is the case\n0: Student does not clearly know what they have to do.",
            "metric_examples": "Example 1",
            "metric_rating_clarifications": "Guidelines",
        },
        version=1,
        max_tokens_override=500,
        temperature_override=0.9,
    )
    assert response.reasoning == "Detailed reasoning about the factorial implementation"
    assert response.rating == 8
    assert response.reason == "Good implementation with proper recursion"
    mock_azure_model.assert_called_with(
        model_name="gpt-4o-mini", disable_streaming=True, max_tokens=500, temperature=0.9
    )


@pytest.mark.asyncio
async def test_generate_text_with_prompt_string(
    mock_azure_model: AsyncMock,
    mock_model: AsyncMock,
) -> None:
    """Test generate_text using a prompt path string."""

    async def async_response():
        response = AsyncMock()
        response.content = json.dumps(
            {
                "reasoning": "Detailed reasoning about the factorial implementation",
                "rating": 8,
                "reason": "Good implementation with proper recursion",
            }
        )
        return response

    mock_model.ainvoke = AsyncMock(return_value=await async_response())

    response = await generate_text(
        prompt="llm_as_a_judge/exercise_only_categorical",
        user_input={
            "exercise": "Write a factorial function",
            "metric_short_title": "Task Is Clear",
            "metric_rating_guidelines": "1: This is the case\n0: Student does not clearly know what they have to do.",
            "metric_examples": "Example 1",
            "metric_rating_clarifications": "Guidelines",
        },
        model_override="gpt-4o",
        max_tokens_override=100,
        temperature_override=0.8,
    )
    assert response.reasoning == "Detailed reasoning about the factorial implementation"
    assert response.rating == 8
    assert response.reason == "Good implementation with proper recursion"
    mock_azure_model.assert_called_with(
        model_name="gpt-4o", disable_streaming=True, max_tokens=100, temperature=0.8
    )


@pytest.mark.asyncio
async def test_generate_text_with_prompt_object(
    mock_azure_model: AsyncMock,
    mock_model: AsyncMock,
) -> None:
    """Test generate_text using a Prompt object."""
    # Create a test prompt object
    prompt = Prompt(
        config=PromptConfig(
            model="gpt-4o-mini",
            input_schema=InputSchemaDefinition.from_yaml_schema(
                {
                    "exercise": "string",
                    "metric_short_title": "string",
                    "metric_rating_guidelines": "string",
                    "metric_examples": "string",
                    "metric_rating_clarifications": "string",
                }
            ),
            output_schema=OutputSchemaDefinition(
                format="json",
                field_definitions={
                    "reasoning": SchemaFieldDefinition(
                        field_type="string", required=True, description="Detailed reasoning"
                    ),
                    "rating": SchemaFieldDefinition(
                        field_type="integer", required=True, description="The final rating value"
                    ),
                    "reason": SchemaFieldDefinition(
                        field_type="string", required=True, description="Concise reason"
                    ),
                },
            ),
            parameters=PromptParameters(max_tokens=1000, temperature=0.7),
        ),
        template="Exercise: {{exercise}}\nMetric: {{metric_short_title}}\nGuidelines: {{metric_rating_guidelines}}\nExamples: {{metric_examples}}\nClarifications: {{metric_rating_clarifications}}",
    )

    async def async_response():
        response = AsyncMock()
        response.content = json.dumps(
            {
                "reasoning": "Detailed reasoning about the factorial implementation",
                "rating": 8,
                "reason": "Good implementation with proper recursion",
            }
        )
        return response

    mock_model.ainvoke = AsyncMock(return_value=await async_response())

    # Test with default parameters
    response = await generate_text(
        prompt=prompt,
        user_input={
            "exercise": "Write a factorial function",
            "metric_short_title": "Task Is Clear",
            "metric_rating_guidelines": "1: This is the case\n0: Student does not clearly know what they have to do.",
            "metric_examples": "Example 1",
            "metric_rating_clarifications": "Guidelines",
        },
    )
    assert response.reasoning == "Detailed reasoning about the factorial implementation"
    assert response.rating == 8
    assert response.reason == "Good implementation with proper recursion"
    mock_azure_model.assert_called_with(
        model_name="gpt-4o-mini", disable_streaming=True, max_tokens=1000, temperature=0.7
    )

    # Test with overrides
    response = await generate_text(
        prompt=prompt,
        user_input={
            "exercise": "Write a factorial function",
            "metric_short_title": "Task Is Clear",
            "metric_rating_guidelines": "1: This is the case\n0: Student does not clearly know what they have to do.",
            "metric_examples": "Example 1",
            "metric_rating_clarifications": "Guidelines",
        },
        model_override="gpt-4o",
        max_tokens_override=500,
        temperature_override=0.9,
    )
    assert response.reasoning == "Detailed reasoning about the factorial implementation"
    assert response.rating == 8
    assert response.reason == "Good implementation with proper recursion"
    mock_azure_model.assert_called_with(
        model_name="gpt-4o", disable_streaming=True, max_tokens=500, temperature=0.9
    )


@pytest.mark.asyncio
async def test_parameter_validation(
    mock_azure_model: AsyncMock,
    mock_model: AsyncMock,
) -> None:
    """Test validation of model parameters."""
    # Create a custom handler to capture logs
    log_messages = []

    class TestHandler(logging.Handler):
        def emit(self, record):
            log_messages.append(record)

    # Add the handler to the logger
    logger = logging.getLogger("exercise_eval.src.utils.prompts")
    handler = TestHandler()
    logger.addHandler(handler)

    async def async_response():
        response = AsyncMock()
        response.content = json.dumps(
            {
                "reasoning": "Detailed reasoning about the factorial implementation",
                "rating": 8,
                "reason": "Good implementation with proper recursion",
            }
        )
        return response

    mock_model.ainvoke = AsyncMock(return_value=await async_response())

    try:
        # Test with missing required input
        with pytest.raises(ValueError, match="Missing required variables"):
            await generate_text(
                "llm_as_a_judge/exercise_only_categorical",
                user_input={"exercise": "test"},  # Missing other required fields
            )

        # Test with extra input (should log warning)
        response = await generate_text(
            "llm_as_a_judge/exercise_only_categorical",
            user_input={
                "exercise": "Write a factorial function",
                "metric_short_title": "Task Is Clear",
                "metric_rating_guidelines": "1: This is the case\n0: Student does not clearly know what they have to do.",
                "metric_examples": "Example 1",
                "metric_rating_clarifications": "Guidelines",
                "extra": "unused",
            },
        )
        assert response.reasoning == "Detailed reasoning about the factorial implementation"
        assert response.rating == 8
        assert response.reason == "Good implementation with proper recursion"
        # Check that the warning was logged
        assert any(
            record.levelname == "WARNING"
            and "Extra variables provided but not used in template: {'extra'}" in record.message
            for record in log_messages
        ), f"Expected warning not found in logs: {log_messages}"

        # Test with non-existent prompt
        with pytest.raises(FileNotFoundError):
            await generate_text(
                "nonexistent",
                user_input={
                    "exercise": "test",
                    "metric_short_title": "Task Is Clear",
                    "metric_rating_guidelines": "Guidelines",
                    "metric_examples": "Example 1",
                    "metric_rating_clarifications": "Clarifications",
                },
            )
    finally:
        # Clean up by removing the handler
        logger.removeHandler(handler)


@pytest.mark.asyncio
async def test_async_error_handling(
    mock_azure_model: AsyncMock,
    mock_model: AsyncMock,
) -> None:
    """Test error handling in async context."""
    # Test model failure
    mock_model.ainvoke.side_effect = Exception("Model error")
    with pytest.raises(Exception, match="Model error"):
        await run_prompt(
            prompt_name="llm_as_a_judge/exercise_only_categorical",
            prompt_inputs={
                "exercise": "Write a factorial function",
                "metric_short_title": "Task Is Clear",
                "metric_rating_guidelines": "1: This is the case\n0: Student does not clearly know what they have to do.",
                "metric_examples": "Example 1",
                "metric_rating_clarifications": "Guidelines",
            },
        )

    # Test structured output failure
    mock_model.with_structured_output.return_value.ainvoke.side_effect = Exception(
        "Structured output error"
    )
    # Should fall back to regular invocation
    mock_model.ainvoke.side_effect = None  # Reset error for regular invocation

    async def async_response():
        response = AsyncMock()
        response.content = json.dumps(
            {
                "reasoning": "Detailed reasoning about the factorial implementation",
                "rating": 8,
                "reason": "Good implementation with proper recursion",
            }
        )
        return response

    mock_model.ainvoke = AsyncMock(return_value=await async_response())

    response = await run_prompt(
        prompt_name="llm_as_a_judge/exercise_only_categorical",
        prompt_inputs={
            "exercise": "Write a factorial function",
            "metric_short_title": "Task Is Clear",
            "metric_rating_guidelines": "1: This is the case\n0: Student does not clearly know what they have to do.",
            "metric_examples": "Example 1",
            "metric_rating_clarifications": "Guidelines",
        },
    )
    assert response.reasoning == "Detailed reasoning about the factorial implementation"
    assert response.rating == 8
    assert response.reason == "Good implementation with proper recursion"
