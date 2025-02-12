"""Path utilities for the Exercise Evaluation Framework."""

from pathlib import Path


def get_project_root() -> Path:
    """Get the absolute path to the project root directory."""
    return Path(__file__).parent.parent.parent.parent


def get_data_dir() -> Path:
    """Get the absolute path to the data directory."""
    return get_project_root() / "data"


def get_output_dir() -> Path:
    """Get the absolute path to the output directory."""
    return get_project_root() / "output"
