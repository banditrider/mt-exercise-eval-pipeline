"""Path utilities for the Exercise Evaluation Framework."""

# Note: We cannot use our logger here due to circular dependencies:
# paths.py -> logger.py -> config.py -> paths.py
# Instead, use print for critical errors if needed.

import glob
import os
from pathlib import Path
from typing import Optional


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


def get_study_exit_survey_path() -> Path:
    """Get the absolute path to the study exit survey results file."""
    return get_human_annotations_dir() / "study_exit_survey_simplified.csv"


def get_prompt_path(prompt_name: str, version: Optional[int] = None) -> Path:
    """Get the path to a prompt file.

    Args:
        prompt_name: Path to the prompt file (e.g. 'llm_as_a_judge/exercise_only_categorical/v001.prompt')
        version: Optional version number. If not provided, latest version is used.

    Returns:
        Path to the prompt file

    Raises:
        FileNotFoundError: If no prompt files are found
        ValueError: If version is specified but not found
    """
    # If prompt_name already includes version, use it directly
    if prompt_name.endswith(".prompt"):
        prompt_path = get_prompts_dir() / prompt_name
        if not prompt_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        return prompt_path

    # Otherwise, look for versioned files
    prompt_dir = get_prompts_dir() / prompt_name
    if not prompt_dir.exists():
        raise FileNotFoundError(f"Prompt directory not found: {prompt_dir}")

    # Get all version files
    version_files = glob.glob(str(prompt_dir / "v*.prompt"))
    if not version_files:
        raise FileNotFoundError(f"No prompt versions found in {prompt_dir}")

    if version is not None:
        # Look for specific version
        version_file = prompt_dir / f"v{version:03d}.prompt"
        if not version_file.exists():
            raise ValueError(f"Version {version} not found for prompt {prompt_name}")
        return version_file

    # Get latest version
    latest_version = max(int(os.path.splitext(os.path.basename(f))[0][1:]) for f in version_files)
    return prompt_dir / f"v{latest_version:03d}.prompt"


def get_single_evals_dir() -> Path:
    """Get the absolute path to the single evaluations output directory."""
    return get_output_dir() / "single_evals"


def get_human_annotations_final_path() -> Path:
    """Get the absolute path to the final human annotations file."""
    return get_human_annotations_dir() / "human_annotation_final_sanity.json"


def get_exercises_by_student_path() -> Path:
    """Get the absolute path to the exercises by student file."""
    return get_data_dir() / "exercises_by_student.json"


def get_exercises_by_student_metrics_path() -> Path:
    return get_data_dir() / "exercises_by_student_metrics.json"
