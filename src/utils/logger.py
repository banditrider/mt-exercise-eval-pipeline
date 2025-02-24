"""Logging configuration for the Exercise Evaluation Framework."""

import logging
import logging.handlers
import sys
from pathlib import Path
from textwrap import shorten as textwrap_shorten
from typing import Any, Dict, Optional, cast

from src.utils.paths import get_project_root

# Default logging configuration
logging_config = {
    "console": {
        "level": "INFO",
        "format": "%(asctime)s - %(levelname)s - %(name)s - %(funcName)s - %(message)s",
        "datefmt": "%H:%M:%S",
    },
    "file": {
        "level": "DEBUG",
        "path": "app.log",
        "format": "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(funcName)s - %(message)s",
        "max_size_mb": 10,
        "backup_count": 5,
        "encoding": "utf-8",
    },
}

# Dictionary to store custom logging levels for different loggers
_custom_levels: Dict[str, Dict[str, str]] = {}


def shorten(message: Any, length: int = 50) -> str:
    """Shorten a message to a maximum length, preserving newlines."""
    return textwrap_shorten(str(message), length, placeholder="...")


def _get_log_level(level_name: str) -> int:
    """Convert a log level name to its numeric value."""
    return getattr(logging, level_name.upper(), logging.INFO)


class ErrorTraceFormatter(logging.Formatter):
    """Custom formatter that automatically includes tracebacks for error logs."""

    def format(self, record: logging.LogRecord) -> str:
        """Format the log record, automatically adding exc_info for errors."""
        # For error logs, ensure we have exc_info if an exception is present
        if record.levelno >= logging.ERROR and not record.exc_info and hasattr(record, "exc_info"):
            record.exc_info = sys.exc_info()

        # Format the basic message
        formatted = super().format(record)

        # If we have exc_text (traceback), add it on a new line
        if hasattr(record, "exc_text") and record.exc_text:
            formatted += "\n" + record.exc_text

        return formatted


def _set_handler_levels(
    logger: logging.Logger, console_level: Optional[str] = None, file_level: Optional[str] = None
) -> None:
    """Set custom levels for a logger's handlers.

    Args:
        logger: The logger to modify
        console_level: Optional custom console handler level
        file_level: Optional custom file handler level
    """
    for handler in logger.handlers:
        if (
            isinstance(handler, logging.StreamHandler)
            and not isinstance(handler, logging.FileHandler)
            and console_level
        ):
            handler.setLevel(_get_log_level(console_level))
        elif isinstance(handler, logging.FileHandler) and file_level:
            handler.setLevel(_get_log_level(file_level))

    # Update the logger's level to the minimum of its handlers
    min_level = min(handler.level for handler in logger.handlers)
    logger.setLevel(min_level)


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
    console_level = getattr(logging, logging_config["console"]["level"].upper(), logging.INFO)
    file_level = getattr(logging, logging_config["file"]["level"].upper(), logging.DEBUG)

    # Define log formatters using our custom formatter
    console_formatter = ErrorTraceFormatter(
        fmt=logging_config["console"]["format"],
        datefmt=logging_config["console"]["datefmt"],
    )
    file_formatter = ErrorTraceFormatter(fmt=logging_config["file"]["format"])

    # Create and configure handlers
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(console_formatter)

    # Use RotatingFileHandler instead of FileHandler
    file_handler = logging.handlers.RotatingFileHandler(
        log_dir / logging_config["file"]["path"],
        maxBytes=logging_config["file"]["max_size_mb"] * 1024 * 1024,
        backupCount=logging_config["file"]["backup_count"],
        encoding=logging_config["file"]["encoding"],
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
    root_logger.debug("Logging system initialized")
    root_logger.debug(
        "Log levels - Console: %s, File: %s",
        logging.getLevelName(console_level),
        logging.getLevelName(file_level),
    )


def get_logger(
    name: Optional[str] = None,
    console_level: Optional[str] = None,
    file_level: Optional[str] = None,
) -> logging.Logger:
    """Get a logger with the given name and optional custom logging levels.

    Args:
        name: The name of the logger, typically __name__ of the module.
              If None, returns the root logger for the package.
        console_level: Optional custom console handler level (e.g., "DEBUG", "INFO", "WARNING")
        file_level: Optional custom file handler level (e.g., "DEBUG", "INFO", "WARNING")

    Returns:
        A configured logger instance

    Example:
        >>> logger = get_logger()  # Alternative: uses root logger, default levels
        >>> logger = get_logger(__name__)  # Default levels
        >>> logger = get_logger(__name__, console_level="DEBUG")  # Custom console level
        >>> logger = get_logger(__name__, file_level="INFO")  # Custom file level
        >>> logger = get_logger(__name__, console_level="DEBUG", file_level="INFO")  # Both custom
    """
    if name is None:
        name = "exercise_eval"
    elif not name.startswith("exercise_eval"):
        name = f"exercise_eval.{name}"

    logger = logging.getLogger(name)

    # If this logger hasn't been customized before and we have custom levels
    if name not in _custom_levels and (console_level or file_level):
        _custom_levels[name] = {
            "console": console_level or logging_config["console"]["level"],
            "file": file_level or logging_config["file"]["level"],
        }
        _set_handler_levels(logger, console_level, file_level)
    # If we have new custom levels different from what was set before
    elif name in _custom_levels and (
        (console_level and console_level != _custom_levels[name]["console"])
        or (file_level and file_level != _custom_levels[name]["file"])
    ):
        _custom_levels[name].update(
            {
                "console": console_level or _custom_levels[name]["console"],
                "file": file_level or _custom_levels[name]["file"],
            }
        )
        _set_handler_levels(logger, console_level, file_level)

    return logger
