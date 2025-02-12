"""Configuration management for the Exercise Evaluation Framework."""

import os
from pathlib import Path
from typing import Any, Dict

import yaml
from dotenv import load_dotenv

from exercise_eval.utils.paths import get_project_root


class DotDict:
    """Dictionary that supports dot notation access to nested dictionaries."""

    def __init__(self, dictionary: Dict[str, Any]) -> None:
        self.__dict__.update(
            {k: DotDict(v) if isinstance(v, dict) else v for k, v in dictionary.items()}
        )

    def __getitem__(self, key: str) -> Any:
        return self.__dict__[key]

    def __getattr__(self, key: str) -> Any:
        """Support attribute access for type checking."""
        return self.__dict__[key]


def _load_config() -> DotDict:
    """Load configuration from YAML and environment variables."""
    # Load environment variables
    load_dotenv()

    # Load YAML configuration
    config_path = get_project_root() / "config" / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as config_file:
        config_dict = yaml.safe_load(config_file)

    # Replace environment variable placeholders
    def replace_env_vars(value: Any) -> Any:
        if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
            env_var = value[2:-1]
            return os.getenv(env_var, "")
        return value

    def process_dict(d: dict) -> dict:
        return {
            k: process_dict(v) if isinstance(v, dict) else replace_env_vars(v) for k, v in d.items()
        }

    config_dict = process_dict(config_dict)

    # Convert to dot notation
    return DotDict(config_dict)


# Export the configuration instance
config = _load_config()
