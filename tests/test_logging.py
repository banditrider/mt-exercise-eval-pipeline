"""Tests for the logging configuration."""

import logging
import os
from pathlib import Path

import pytest

from src.utils.logger import get_logger, setup_logging
from src.utils.paths import get_project_root


@pytest.fixture
def log_file():
    """Fixture to provide a test log file path and clean it up after tests."""
    log_dir = get_project_root() / "logs"
    log_path = log_dir / "app.log"

    # Ensure any existing handlers are removed
    root_logger = logging.getLogger("exercise_eval")
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Delete existing log file if it exists
    if log_path.exists():
        log_path.unlink()

    yield log_path

    # Cleanup after test
    if log_path.exists():
        log_path.unlink()


def test_logging_setup(log_file):
    """Test that logging is properly configured."""
    setup_logging()

    # Test both ways of getting a logger
    module_logger = get_logger(__name__)  # Module-specific logger
    root_logger = get_logger()  # Root package logger

    # Test different log levels
    test_message = "Test logging message"
    module_logger.debug(f"Debug: {test_message}")
    module_logger.info(f"Info: {test_message}")
    root_logger.warning(f"Warning: {test_message}")
    root_logger.error(f"Error: {test_message}")

    # Verify log file was created
    assert log_file.exists(), "Log file should be created"

    # Read log file contents
    with open(log_file, "r", encoding="utf-8") as f:
        log_contents = f.read()

    # Verify all log levels appear in file
    assert "Debug: Test logging message" in log_contents, "Debug message should be in log file"
    assert "Info: Test logging message" in log_contents, "Info message should be in log file"
    assert "Warning: Test logging message" in log_contents, "Warning message should be in log file"
    assert "Error: Test logging message" in log_contents, "Error message should be in log file"

    # Verify log file contains detailed information
    assert "test_logging.py" in log_contents, "Log should contain source file name"
    assert "test_logging_setup" in log_contents, "Log should contain function name"
    assert "exercise_eval.test_logging" in log_contents, "Log should contain module path"


def test_logger_namespace():
    """Test that logger namespaces are properly set."""
    setup_logging()

    # Test different ways of getting loggers
    logger1 = get_logger(__name__)
    logger2 = get_logger()
    logger3 = get_logger("custom_name")

    assert logger1.name.startswith(
        "exercise_eval."
    ), "Module logger should be in exercise_eval namespace"
    assert logger2.name == "exercise_eval", "Root logger should be exercise_eval"
    assert logger3.name.startswith(
        "exercise_eval."
    ), "Custom logger should be in exercise_eval namespace"


def test_log_rotation(log_file):
    """Test that log rotation works."""
    setup_logging()
    logger = get_logger()

    # Write enough logs to trigger rotation
    large_message = "x" * 1024 * 1024  # 1MB message
    for _ in range(12):  # Should create multiple log files
        logger.info(large_message)

    # Check that backup files were created
    log_dir = log_file.parent
    backup_files = list(log_dir.glob("app.log.*"))
    assert len(backup_files) > 0, "Backup log files should be created"


def test_log_directory_creation():
    """Test that log directory is created if it doesn't exist."""
    log_dir = get_project_root() / "logs"

    # Remove log directory if it exists
    if log_dir.exists():
        for file in log_dir.iterdir():
            file.unlink()
        log_dir.rmdir()

    assert not log_dir.exists(), "Log directory should not exist before test"

    # Setup logging
    setup_logging()

    assert log_dir.exists(), "Log directory should be created"
    assert log_dir.is_dir(), "logs should be a directory"


def test_error_traceback_inclusion(log_file):
    """Test that error logs automatically include tracebacks."""
    setup_logging()
    logger = get_logger("test_error_logger")

    # Test normal logging (should not have None appended)
    normal_message = "This is a normal log message"
    logger.info(normal_message)

    # Create a nested function to generate a traceback
    def nested_function():
        raise ValueError("Test error for traceback")

    # Capture the error with traceback
    try:
        nested_function()
    except Exception:
        logger.error("An error occurred")

    # Read log file contents
    with open(log_file, "r", encoding="utf-8") as f:
        log_contents = f.read()

    # Verify normal message doesn't have None appended
    assert "None" not in log_contents, "Normal log messages should not have None appended"

    # Find the error message and traceback
    error_lines = [line for line in log_contents.splitlines() if "An error occurred" in line]
    assert len(error_lines) == 1, "Should find exactly one error message"
    error_line = error_lines[0]

    # Get the next line after the error message
    lines = log_contents.splitlines()
    error_line_idx = lines.index(error_line)
    next_line = lines[error_line_idx + 1]

    # Verify traceback starts on the next line
    assert (
        "Traceback (most recent call last):" in next_line
    ), "Traceback should start on the line after the error message"

    # Verify all required traceback components are present
    assert "test_logging.py" in log_contents, "Source file missing from traceback"
    assert "nested_function" in log_contents, "Function name missing from traceback"
    assert (
        "ValueError: Test error for traceback" in log_contents
    ), "Error message missing from traceback"
    assert "An error occurred" in log_contents, "Original error message missing from log"
