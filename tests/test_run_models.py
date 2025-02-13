"""Tests for model running functionality."""

import logging
import warnings
from pathlib import Path
from typing import Any, Dict, Generator
from unittest.mock import MagicMock, patch

import pytest

from src.utils.prompts import InputSchema, OutputSchema, Prompt, PromptConfig, PromptParameters
from src.utils.run_models import generate_text, run_prompt


@pytest.fixture
def mock_model() -> MagicMock:
    """Create a mock model that returns a fixed response."""
    mock = MagicMock()
    mock.invoke.return_value.content = "Test response"
    return mock


@pytest.fixture
def mock_azure_model(mock_model: MagicMock) -> Generator[MagicMock, None, None]:
    """Mock the get_azure_model function."""
    with patch("src.utils.run_models.get_azure_model", return_value=mock_model) as mock_get:
        yield mock_get


def test_run_prompt_with_parameters(
    mock_azure_model: MagicMock,
    mock_model: MagicMock,
    test_prompts_dir: Path,
    mock_project_root: None,
) -> None:
    """Test running a prompt with various parameter configurations."""
    # Test with prompt parameters
    response = run_prompt(prompt_name="test", prompt_inputs={"text": "Hello"}, version=1)
    assert response == "Test response"
    mock_azure_model.assert_called_with(
        model_name="gpt-4o", disable_streaming=True, max_tokens=2000, temperature=0.7
    )

    # Test with parameter overrides
    response = run_prompt(
        prompt_name="test",
        prompt_inputs={"text": "Hello"},
        version=1,
        max_tokens_override=500,
        temperature_override=0.9,
    )
    mock_azure_model.assert_called_with(
        model_name="gpt-4o", disable_streaming=True, max_tokens=500, temperature=0.9
    )


def test_generate_text_with_prompt_string(
    mock_azure_model: MagicMock,
    mock_model: MagicMock,
    test_prompts_dir: Path,
    mock_project_root: None,
) -> None:
    """Test generate_text using a prompt path string."""
    response = generate_text(
        prompt="test",
        user_input={"text": "Hello"},
        model_override="gpt-4",
        max_tokens_override=100,
        temperature_override=0.8,
    )
    assert response == "Test response"
    mock_azure_model.assert_called_with(
        model_name="gpt-4", disable_streaming=True, max_tokens=100, temperature=0.8
    )


def test_generate_text_with_prompt_object(
    mock_azure_model: MagicMock,
    mock_model: MagicMock,
) -> None:
    """Test generate_text using a Prompt object."""
    # Create a test prompt object
    prompt = Prompt(
        config=PromptConfig(
            model="gpt-4o",
            input=InputSchema(schema={"text": "string"}),
            output=OutputSchema(format="text"),
            parameters=PromptParameters(max_tokens=1000, temperature=0.7),
        ),
        template="Process: {{text}}",
    )

    # Test with default parameters
    response = generate_text(prompt=prompt, user_input={"text": "Hello"})
    assert response == "Test response"
    mock_azure_model.assert_called_with(
        model_name="gpt-4o", disable_streaming=True, max_tokens=1000, temperature=0.7
    )

    # Test with overrides
    response = generate_text(
        prompt=prompt,
        user_input={"text": "Hello"},
        model_override="gpt-4",
        max_tokens_override=500,
        temperature_override=0.9,
    )
    mock_azure_model.assert_called_with(
        model_name="gpt-4", disable_streaming=True, max_tokens=500, temperature=0.9
    )


def test_parameter_validation(
    mock_azure_model: MagicMock,
    mock_model: MagicMock,
    test_prompts_dir: Path,
    mock_project_root: None,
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

    try:
        # Test with missing required input
        with pytest.raises(ValueError, match="Missing required variables"):
            generate_text("test", user_input={})

        # Test with extra input (should log warning)
        generate_text("test", user_input={"text": "Hello", "extra": "unused"})
        # Check that the warning was logged with the correct message
        assert any(
            record.levelname == "WARNING"
            and "Extra variables provided but not used in template: {'extra'}" in record.message
            for record in log_messages
        ), f"Expected warning not found in logs: {log_messages}"

        # Test with non-existent prompt
        with pytest.raises(FileNotFoundError):
            generate_text("nonexistent", user_input={"text": "Hello"})
    finally:
        # Clean up by removing the handler
        logger.removeHandler(handler)
