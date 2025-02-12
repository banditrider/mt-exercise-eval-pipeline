"""Logging configuration for the Exercise Evaluation Framework."""

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Any, Dict, Optional, cast

from exercise_eval import config
from exercise_eval.utils.paths import get_project_root


def setup_logging() -> None:
    """Set up logging configuration for both console and file output.

    This function configures logging with the following features:
    - Console output with configurable level (default: INFO)
    - File output with configurable level (default: DEBUG)
    - Automatic log directory creation
    - Custom formatting for different handlers
    - Rotating file handler for log rotation
    """
    # Ensure log directory exists
    log_dir = get_project_root() / "logs"
    log_dir.mkdir(exist_ok=True)

    # Get log levels from config
    console_level = getattr(logging, config.logging.console.level.upper(), logging.INFO)  # type: ignore
    file_level = getattr(logging, config.logging.file.level.upper(), logging.DEBUG)  # type: ignore

    # Define log formatters
    console_formatter = logging.Formatter(
        fmt="%(asctime)s - %(levelname)s - %(name)s - %(funcName)s - %(message)s",
        datefmt="%H:%M:%S",
    )
    file_formatter = logging.Formatter(
        fmt=(
            "%(asctime)s - %(name)s - %(levelname)s - "
            "%(filename)s:%(lineno)d - %(funcName)s - %(message)s"
        )
    )

    # Create and configure handlers
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(console_formatter)

    # Use RotatingFileHandler instead of FileHandler
    file_handler = logging.handlers.RotatingFileHandler(
        log_dir / config.logging.file.path,  # type: ignore
        maxBytes=config.logging.file.max_size_mb * 1024 * 1024,  # type: ignore
        backupCount=config.logging.file.backup_count,  # type: ignore
        encoding=config.logging.file.encoding,  # type: ignore
    )
    file_handler.setLevel(file_level)
    file_handler.setFormatter(file_formatter)

    # Configure root logger
    root_logger = logging.getLogger("exercise_eval")
    root_logger.setLevel(min(console_level, file_level))
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    # Prevent propagation to avoid duplicate logs
    root_logger.propagate = False

    # Log initial configuration
    root_logger.info("Logging system initialized")
    root_logger.debug(
        "Log levels - Console: %s, File: %s",
        logging.getLevelName(console_level),
        logging.getLevelName(file_level),
    )


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Get a logger with the given name.

    Args:
        name: The name of the logger, typically __name__ of the module.
              If None, returns the root logger for the package.

    Returns:
        A configured logger instance

    Example:
        >>> logger = get_logger(__name__)  # Recommended: provides file context
        >>> logger = get_logger()  # Alternative: uses root logger
    """
    if name is None:
        return logging.getLogger("exercise_eval")

    # Ensure the logger name is properly namespaced
    if not name.startswith("exercise_eval"):
        name = f"exercise_eval.{name}"

    return logging.getLogger(name)
