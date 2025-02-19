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


def get_results_dir() -> Path:
    """Get the absolute path to the evaluation results directory."""
    results_dir = get_output_dir() / "results"
    return results_dir


def get_run_dir(timestamp: str) -> Path:
    """Get the absolute path to a specific run directory.

    Args:
        timestamp: Timestamp string in format YYYY-MM-DD_HH-MM-SS

    Returns:
        Path to the run directory
    """
    run_dir = get_results_dir() / timestamp
    return run_dir


def get_metric_dir(run_dir: Path, metric_id: str) -> Path:
    """Get the absolute path to a metric's results directory within a run.

    Args:
        run_dir: Path to the run directory
        metric_id: ID of the metric (e.g., 'task-is-clear')

    Returns:
        Path to the metric directory
    """
    metric_dir = run_dir / metric_id
    return metric_dir


def get_method_dir(metric_dir: Path, method: str) -> Path:
    """Get the absolute path to a method's results directory within a metric.

    Args:
        metric_dir: Path to the metric directory
        method: Name of the evaluation method (e.g., 'llm-as-a-judge')

    Returns:
        Path to the method directory
    """
    method_dir = metric_dir / method
    return method_dir


def get_human_annotations_dir() -> Path:
    """Get the absolute path to the human annotations directory."""
    human_dir = get_data_dir() / "human"
    return human_dir


def get_human_annotations_path(filename: str = "random_human_annotations.json") -> Path:
    """Get the absolute path to a human annotations file.

    Args:
        filename: Name of the annotations file (default: random_human_annotations.json)

    Returns:
        Path to the human annotations file
    """
    return get_human_annotations_dir() / filename
