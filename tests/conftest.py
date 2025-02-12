"""Test configuration and common fixtures."""

import os
from pathlib import Path
from typing import Generator

import pytest


@pytest.fixture
def test_config_path(tmp_path: Path) -> Path:
    """Create a temporary config.yaml for testing."""
    config_content = """
project:
  name: "Test Project"
  version: "0.1.0"

models:
  default:
    temperature: 0.5
    max_tokens: 1000
    model: "gpt-4"

api:
  base_url: "https://api.test.com/v1"
  timeout: 10
  key: ${OPENAI_API_KEY}  # Will be loaded from environment

output:
  base_dir: "test_output"
  file_format: "json"

logging:
  level: "DEBUG"
  file: "test.log"
"""
    # Create config directory in the temp path
    config_dir = tmp_path / "config"
    config_dir.mkdir(exist_ok=True)

    # Create the config file
    config_file = config_dir / "config.yaml"
    config_file.write_text(config_content)
    return config_file


@pytest.fixture
def mock_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set up mock environment variables for testing."""
    test_vars = {
        "OPENAI_API_KEY": "test-openai-key",
        "ANTHROPIC_API_KEY": "test-anthropic-key",
        "OPENAI_ORG_ID": "test-org-id",
    }
    for key, value in test_vars.items():
        monkeypatch.setenv(key, value)


@pytest.fixture
def clean_config_import() -> Generator[None, None, None]:
    """Ensure config module is reloaded for each test."""
    # Remove config module from sys.modules if it exists
    import sys

    if "exercise_eval.config" in sys.modules:
        del sys.modules["exercise_eval.config"]
    yield


@pytest.fixture
def real_config() -> Generator[None, None, None]:
    """Use the real configuration for integration tests.

    This fixture ensures we're using the actual config.yaml and .env files,
    which is necessary for tests that need to make real API calls.
    """
    # First, ensure we have a clean import
    import sys

    if "exercise_eval.config" in sys.modules:
        del sys.modules["exercise_eval.config"]

    # No mocking needed - we'll use the real config
    yield


def pytest_configure(config: pytest.Config) -> None:
    """Add custom markers."""
    config.addinivalue_line(
        "markers", "integration: mark test as integration test that uses real config and API calls"
    )
