"""Exercise Evaluation Framework package.

This package provides tools and utilities for evaluating LLM-based programming exercises.
It includes configuration management, model handling, and evaluation utilities.
"""

from src.utils.logger import get_logger, setup_logging

# Initialize logging when the package is imported
setup_logging()

# Get the package-level logger
logger = get_logger(__name__)


# Log package initialization
logger.debug("Module initialized.")
