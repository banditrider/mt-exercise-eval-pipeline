"""Tests for the configuration system."""

from typing import Generator

import pytest
import yaml

from exercise_eval import get_project_root
from exercise_eval.config import DotDict


def test_config_loads_correctly(
    clean_config_import: Generator[None, None, None],
    test_config_path: pytest.Path,
    mock_env_vars: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that configuration loads correctly with environment variables."""
    # Mock the config path to use our test config
    monkeypatch.setattr("exercise_eval.get_project_root", lambda: test_config_path.parent.parent)

    # Import config afresh (clean_config_import ensures this)
    from exercise_eval.config import config

    # Test basic config values
    assert config.project.name == "Test Project"
    assert config.project.version == "0.1.0"

    # Test model config
    assert config.models.default.temperature == 0.5
    assert config.models.default.max_tokens == 1000

    # Test that environment variables are loaded
    assert config.api.key == "test-openai-key"

    # Test dictionary-style access also works
    assert config["project"]["name"] == "Test Project"


def test_config_validation(
    clean_config_import: Generator[None, None, None],
    test_config_path: pytest.Path,
    mock_env_vars: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that configuration works with invalid YAML."""
    # Mock the config path
    monkeypatch.setattr("exercise_eval.get_project_root", lambda: test_config_path.parent.parent)

    # Modify the test config to have invalid YAML
    invalid_config = "invalid: yaml: content: ["
    test_config_path.write_text(invalid_config)

    # Attempt to load config with invalid YAML should raise an error
    with pytest.raises(yaml.YAMLError):
        from exercise_eval.config import config
