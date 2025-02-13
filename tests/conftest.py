"""Test configuration and common fixtures."""

import os
from pathlib import Path
from typing import Generator

import pytest

from src.utils.paths import get_prompts_dir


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


@pytest.fixture
def test_prompts_dir(tmp_path: Path) -> Path:
    """Create a temporary prompts directory with test prompts."""
    # Create the full directory structure
    prompts_dir = tmp_path / "data" / "prompts" / "test"
    prompts_dir.mkdir(parents=True)

    # Create v001.prompt - text output
    v001_content = """---
model: gpt-4o
input:
  schema:
    text: string
output:
  format: text
parameters:
  max_tokens: 2000
  temperature: 0.7
---
Process the following text:

Text: {{text}}

Provide a concise summary."""

    v001_path = prompts_dir / "v001.prompt"
    v001_path.write_text(v001_content)

    # Create v002.prompt - JSON output
    v002_content = """---
model: gpt-4o
input:
  schema:
    text: string
output:
  format: json
  schema:
    summary: string, brief summary of the text
    sentiment?: string, detected sentiment if any
    keywords?: string[], key topics or themes
parameters:
  max_tokens: 1000
  temperature: 0.5
---
Analyze the following text and provide structured output:

Text: {{text}}

Provide analysis in the requested JSON format."""

    v002_path = prompts_dir / "v002.prompt"
    v002_path.write_text(v002_content)

    return tmp_path


@pytest.fixture
def mock_project_root(monkeypatch: pytest.MonkeyPatch, test_prompts_dir: Path) -> None:
    """Mock the project root to use our test directory."""
    # Mock both get_project_root and get_prompts_dir
    monkeypatch.setattr("src.utils.paths.get_project_root", lambda: test_prompts_dir)
    monkeypatch.setattr(
        "src.utils.paths.get_prompts_dir", lambda: test_prompts_dir / "data" / "prompts"
    )
