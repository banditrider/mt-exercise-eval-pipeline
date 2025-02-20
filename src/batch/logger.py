"""Logging configuration for batch operations."""

import logging
from pathlib import Path

from src.utils.logger import ErrorTraceFormatter, get_logger
from src.utils.paths import get_project_root


def setup_batch_logger() -> logging.Logger:
    """Set up a dedicated logger for batch operations.

    Returns:
        Logger instance configured to write to openai_batches.log
    """
    # Get the base logger
    logger = get_logger("exercise_eval.batch")

    # Create batch log file handler
    log_dir = get_project_root() / "logs"
    log_dir.mkdir(exist_ok=True)

    batch_log_file = log_dir / "openai_batches.log"
    file_handler = logging.FileHandler(batch_log_file, encoding="utf-8")

    # Set formatter
    formatter = ErrorTraceFormatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(funcName)s - %(message)s"
    )
    file_handler.setFormatter(formatter)

    # Set level to DEBUG for detailed logging
    file_handler.setLevel(logging.DEBUG)

    # Add handler to logger
    logger.addHandler(file_handler)

    return logger


# Create and export the batch logger instance
batch_logger = setup_batch_logger()
