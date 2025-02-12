"""Exercise Evaluation Framework package."""

# Import and expose the config object
from .config import config
from .utils.logging import setup_logging
from .utils.paths import get_data_dir, get_output_dir, get_project_root

# Initialize logging
setup_logging()

# Export these functions and objects so they're available when importing the package
__all__ = ["get_project_root", "get_data_dir", "get_output_dir", "config"]
