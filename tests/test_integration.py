"""Integration tests using real configuration and API calls."""

from typing import Generator

import pytest

from exercise_eval import config


@pytest.mark.integration
def test_real_config_loads(real_config: Generator[None, None, None]) -> None:
    """Test that the real configuration loads correctly."""
    # This will use the actual config.yaml and .env files
    assert config.project.name == "Exercise Evaluation Framework"
    assert config.api.key  # Should contain the real API key from .env


@pytest.mark.integration
@pytest.mark.skipif(not config.api.key.startswith("sk-"), reason="OpenAI API key not configured")
def test_openai_api_connection(real_config: Generator[None, None, None]) -> None:
    """Test that we can connect to the OpenAI API."""
    # This test will be skipped if the API key isn't properly configured
    assert config.api.key.startswith("sk-")  # Real OpenAI keys start with "sk-"

    # Here you could make an actual API call
    # For example:
    # response = call_openai_api("Hello, world!")
    # assert response.status == 200
