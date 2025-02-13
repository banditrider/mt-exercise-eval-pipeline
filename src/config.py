"""Configuration management for the Exercise Evaluation Framework."""

import os
from pathlib import Path
from typing import Any, Dict

import yaml
from dotenv import load_dotenv

from src.utils.dot_dict import DotDict
from src.utils.logger import get_logger
from src.utils.paths import get_project_root

# Get module logger
logger = get_logger(__name__)


def _load_config() -> DotDict:
    """Load configuration from YAML and environment variables."""
    # Load environment variables
    load_dotenv()
    logger.debug("Environment variables loaded")

    # Load YAML configuration
    config_path = get_project_root() / "config" / "config.yaml"
    logger.debug(f"Loading configuration from {config_path}")
    with open(config_path, "r", encoding="utf-8") as config_file:
        config_dict = yaml.safe_load(config_file)
    logger.debug("YAML configuration loaded")

    # Replace environment variable placeholders
    def replace_env_vars(value: Any) -> Any:
        if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
            env_var = value[2:-1]
            env_value = os.getenv(env_var, "")
            logger.debug(f"Adding environment variable {env_var} to config")
            return env_value
        return value

    def process_dict(d: dict) -> dict:
        return {
            k: process_dict(v) if isinstance(v, dict) else replace_env_vars(v) for k, v in d.items()
        }

    logger.debug("Processing configuration with environment variables")
    config_dict = process_dict(config_dict)

    # Convert to dot notation
    logger.debug("Converting configuration to dot notation")
    return DotDict(config_dict)


# Export the configuration instance
config = _load_config()
logger.debug("Configuration loaded and ready")
