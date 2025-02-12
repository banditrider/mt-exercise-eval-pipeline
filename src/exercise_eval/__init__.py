"""Exercise Evaluation Framework package."""

from pathlib import Path

# Import and expose the config object
from .config import config


def get_project_root() -> Path:
    """Get the absolute path to the project root directory."""
    return Path(__file__).parent.parent.parent


def get_data_dir() -> Path:
    """Get the absolute path to the data directory."""
    return get_project_root() / "data"


def get_output_dir() -> Path:
    """Get the absolute path to the output directory."""
    return get_project_root() / "output"


# Export these functions and objects so they're available when importing the package
__all__ = ["get_project_root", "get_data_dir", "get_output_dir", "config"]
