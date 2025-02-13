"""Tests for the configuration system."""

from pathlib import Path
from typing import Generator

import pytest
import yaml

from src.utils.paths import get_project_root


def test_config_loads_correctly(
    clean_config_import: Generator[None, None, None],
    test_config_path: Path,
    mock_env_vars: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that configuration loads correctly with environment variables."""
    # Mock the config path to use our test config
    monkeypatch.setattr("src.utils.paths.get_config_path", lambda: test_config_path)

    # Import config afresh (clean_config_import ensures this)
    from src.config import config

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
    test_config_path: Path,
    mock_env_vars: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that configuration works with invalid YAML."""
    # Mock the config path
    monkeypatch.setattr("src.utils.paths.get_config_path", lambda: test_config_path)

    # Modify the test config to have invalid YAML
    invalid_config = "invalid: yaml: content: ["
    test_config_path.write_text(invalid_config)

    # Attempt to load config with invalid YAML should raise an error
    with pytest.raises(yaml.YAMLError):
        # Import config afresh to trigger reload
        from src.config import config  # noqa: F401
