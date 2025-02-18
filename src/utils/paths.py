"""Path utilities for the Exercise Evaluation Framework."""

# Note: We cannot use our logger here due to circular dependencies:
# paths.py -> logger.py -> config.py -> paths.py
# Instead, use print for critical errors if needed.

from pathlib import Path


def get_project_root() -> Path:
    """Get the absolute path to the project root directory."""
    root = Path(__file__).parent.parent.parent
    return root


def get_data_dir() -> Path:
    """Get the absolute path to the data directory."""
    data_dir = get_project_root() / "data"
    return data_dir


def get_prompts_dir() -> Path:
    """Get the absolute path to the prompts directory."""
    prompts_dir = get_data_dir() / "prompts"
    return prompts_dir


def get_output_dir() -> Path:
    """Get the absolute path to the output directory."""
    output_dir = get_project_root() / "output"
    return output_dir


def get_config_path() -> Path:
    """Get the absolute path to the config.yaml file."""
    config_path = get_project_root() / "config" / "config.yaml"
    return config_path


def get_dataset_path() -> Path:
    """Get the absolute path to the dataset.json file."""
    dataset_path = get_data_dir() / "dataset.json"
    return dataset_path


def get_metric_versions_dir() -> Path:
    """Get the absolute path to the metric versions directory."""
    metric_versions_dir = get_data_dir() / "metric_versions"
    return metric_versions_dir


def get_metric_file_path(metric_file_name: str) -> Path:
    """Get the absolute path to a specific metric file.

    Args:
        metric_file_name: Name of the metric file (e.g., 'metrics_002')

    Returns:
        Path to the metric JSON file
    """
    return get_metric_versions_dir() / f"{metric_file_name}.json"
