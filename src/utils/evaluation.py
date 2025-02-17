"""Evaluation functionality for exercise evaluation pipeline."""

import json
import logging
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from pydantic import BaseModel
from tqdm import tqdm

from src.config import config
from src.evaluation_methods.registry import get_method
from src.utils.exercise_formatting import exercise_to_string
from src.utils.logger import get_logger
from src.utils.paths import get_data_dir

logger = get_logger(__name__)


class MethodEvaluation(BaseModel):
    """Model for method evaluation results."""

    method: str
    technique_id: str
    score: float
    technique_metadata: Dict[str, Any]


class MetricResult(BaseModel):
    """Model for metric evaluation results."""

    metric_id: str
    evaluations: List[MethodEvaluation]
    exclusion_reason: Optional[str] = None


class ExerciseEvaluation(BaseModel):
    """Model for exercise evaluation results."""

    exercise_id: str
    metric_results: List[MetricResult]


class EvaluationError(BaseModel):
    """Model for evaluation errors."""

    exercise_id: str
    method_id: str
    error_message: str
    error_type: Optional[str] = None
    error_details: Optional[Dict[str, Any]] = None


class EvaluationRun(BaseModel):
    """Model for evaluation run results."""

    run_id: str
    timestamp: str
    duration_seconds: float
    duration_formatted: str
    num_exercises_in_dataset: int
    num_exercises_evaluated: int
    num_metrics_evaluated: int
    num_errors: int
    errors: List[EvaluationError]


class EvaluationOutput(BaseModel):
    """Model for complete evaluation output."""

    evaluation_run: EvaluationRun
    evaluation_config_reference: str
    technique_config_reference: str
    metrics_reference: str
    dataset_reference: str
    run_output_folder_path: str
    evaluations: List[ExerciseEvaluation]


def resolve_data_path(path: str) -> Path:
    """Resolve a path relative to the data directory.

    Args:
        path: Path relative to workspace or data directory

    Returns:
        Resolved absolute path
    """
    if path.startswith("data/"):
        # Remove data/ prefix if present
        path = path[5:]
    return get_data_dir() / path


def load_dataset(dataset_path: str) -> List[Dict[str, Any]]:
    """Load the dataset from a JSON file.

    Args:
        dataset_path: Path to the dataset JSON file

    Returns:
        List of datapoints from the dataset
    """
    full_path = resolve_data_path(dataset_path)
    with open(full_path, "r") as f:
        return json.load(f)


def prepare_technique_data(
    exercise: Dict[str, Any],
    metric_config: Dict[str, Any],
) -> Dict[str, Any]:
    """Prepare technique data for evaluation.

    Args:
        exercise: Exercise content to evaluate (from datapoint['exercise'])
        metric_config: Configuration for the metric

    Returns:
        Dictionary containing technique data
    """
    return {
        "exercise": exercise_to_string(exercise),  # Convert exercise to string format
        "metric_short_title": metric_config["short_title"],
        "metric_rating_guidelines": metric_config["rating"],
        "metric_examples": metric_config["examples"],
        "metric_rating_clarifications": metric_config["rating_clarifications_and_guidelines"],
    }


def evaluate_datapoint(
    datapoint: Dict[str, Any],
    metric_methods: Dict[str, Dict[str, List[str]]],
    technique_config: Dict[str, Any],
    metrics_config: Dict[str, Any],
) -> Tuple[List[MetricResult], List[EvaluationError]]:
    """Evaluate a single datapoint using the specified metrics and techniques.

    Args:
        datapoint: Dataset entry containing the exercise to evaluate
        metric_methods: Dictionary mapping metric IDs to evaluation techniques
        technique_config: Configuration for evaluation techniques
        metrics_config: Configuration for metrics

    Returns:
        Tuple of (metric results, errors)
    """
    metric_results: List[MetricResult] = []
    errors: List[EvaluationError] = []
    exercise_id = datapoint.get("exercise_uuid") or datapoint.get("id")

    logger.debug(f"Starting evaluation of exercise {exercise_id}")
    logger.debug(f"Number of metrics to evaluate: {len(metric_methods)}")

    # Extract the exercise content from the datapoint
    exercise = datapoint.get("exercise")
    if not exercise:
        logger.error(f"No exercise content found in datapoint {exercise_id}")
        return [], [
            EvaluationError(
                exercise_id=exercise_id,
                method_id="data_validation",
                error_message="No exercise content found in datapoint",
                error_type="DataValidationError",
                error_details={"datapoint_keys": list(datapoint.keys())},
            )
        ]

    # Get exercise type
    exercise_type = exercise.get("answer_type")
    if not exercise_type:
        logger.error(f"No answer_type found in exercise {exercise_id}")
        return [], [
            EvaluationError(
                exercise_id=exercise_id,
                method_id="data_validation",
                error_message="No answer_type found in exercise",
                error_type="DataValidationError",
                error_details={"exercise_keys": list(exercise.keys())},
            )
        ]

    for metric_id, method_config in metric_methods.items():
        method_evaluations: List[MethodEvaluation] = []

        # Get metric configuration
        metric_config = next(
            (m for m in metrics_config["metrics"] if m["metric_id"] == metric_id), None
        )
        if not metric_config:
            logger.warning(f"No configuration found for metric {metric_id}")
            continue

        # Check if metric should be excluded based on exercise type
        if metric_config.get("radio_only") and exercise_type != "radio_button":
            logger.debug(f"Skipping metric {metric_id} - requires radio button exercise")
            metric_results.append(
                MetricResult(
                    metric_id=metric_id,
                    evaluations=[],
                    exclusion_reason=f"metric not applicable to exercise of type {exercise_type}",
                )
            )
            continue

        if metric_config.get("numerical_only") and exercise_type != "numerical":
            logger.debug(f"Skipping metric {metric_id} - requires numerical exercise")
            metric_results.append(
                MetricResult(
                    metric_id=metric_id,
                    evaluations=[],
                    exclusion_reason=f"metric not applicable to exercise of type {exercise_type}",
                )
            )
            continue

        logger.debug(f"Evaluating metric: {metric_id} ({metric_config['short_title']})")
        logger.debug(
            f"Number of evaluation techniques: {len(method_config.get('eval_techniques', []))}"
        )

        # Process each evaluation technique for this metric
        for technique_name in method_config.get("eval_techniques", []):
            technique_id = f"{technique_name}"
            try:
                # Get technique configuration
                technique = technique_config["techniques"].get(technique_name)
                if not technique:
                    raise ValueError(f"Technique {technique_name} not found in configuration")

                logger.debug(f"Using technique: {technique_name}")
                logger.debug(f"Method: {technique['method']}")
                logger.debug(f"Model: {technique['config']['models'][0]}")

                # Prepare technique data
                technique_data = prepare_technique_data(exercise, metric_config)

                # Get the appropriate evaluation method
                method = get_method(technique["method"])

                # Run evaluation using the method
                score, technique_metadata = method.evaluate(
                    technique_config=technique,
                    exercise_data=exercise,  # Pass just the exercise content
                    technique_data=technique_data,
                    metric_config=metric_config,
                )

                method_evaluations.append(
                    MethodEvaluation(
                        method=technique["method"],
                        technique_id=f"{technique_name}_{technique['config']['models'][0]}",
                        score=score,
                        technique_metadata=technique_metadata,
                    )
                )
                logger.debug(f"Successfully evaluated {technique_name} with score {score}")

            except Exception as e:
                error_msg = str(e)
                logger.error(f"Error evaluating {metric_id} with {technique_name}: {error_msg}")
                logger.debug(f"Exercise content: {json.dumps(exercise, indent=2)}")

                # Get traceback if available
                tb_str = None
                if sys.exc_info()[2] is not None:
                    tb_str = "".join(traceback.format_exception(*sys.exc_info()))

                error_message = (
                    error_msg if tb_str is None else f"{error_msg}\n\nTraceback:\n{tb_str}"
                )

                # Extract error type and details
                error_type = error_msg.split(":")[0] if ":" in error_msg else "UnknownError"
                error_details = {
                    "metric_id": metric_id,
                    "technique_name": technique_name,
                    "traceback": tb_str,
                }

                errors.append(
                    EvaluationError(
                        exercise_id=exercise_id,
                        method_id=technique_id,
                        error_message=error_message,
                        error_type=error_type,
                        error_details=error_details,
                    )
                )

        if method_evaluations:
            metric_results.append(MetricResult(metric_id=metric_id, evaluations=method_evaluations))
            logger.debug(f"Added {len(method_evaluations)} evaluations for metric {metric_id}")

    logger.debug(f"Completed evaluation of exercise {exercise_id}")
    logger.debug(f"Results: {len(metric_results)} metrics evaluated, {len(errors)} errors")
    return metric_results, errors


def format_duration(seconds: float) -> str:
    """Format duration in seconds to a human readable string.

    Args:
        seconds: Duration in seconds

    Returns:
        Formatted string with days, hours, minutes, seconds
    """
    days, remainder = divmod(int(seconds), 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, seconds = divmod(remainder, 60)

    parts = []
    if days > 0:
        parts.append(f"{days}d")
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    if seconds > 0 or not parts:  # include seconds if it's the only non-zero value
        parts.append(f"{seconds}s")

    return " ".join(parts)


def run_evaluation(
    eval_config_path: str,
    max_exercises: Optional[int] = None,
    only_eval_metrics: Optional[List[str]] = None,
) -> EvaluationOutput:
    """Run an evaluation using the specified configuration.

    Args:
        eval_config_path: Path to the evaluation configuration file
        max_exercises: Maximum number of exercises to evaluate (overrides config)
        only_eval_metrics: List of metrics to evaluate (overrides config)

    Returns:
        Evaluation results

    Raises:
        ValueError: If any of the specified metrics do not exist in the metrics configuration
    """
    start_time = datetime.now()

    # Load evaluation configuration
    eval_config_file = resolve_data_path(eval_config_path)
    logger.debug(f"Loading evaluation config from: {eval_config_file}")
    with open(eval_config_file, "r") as f:
        eval_config = yaml.safe_load(f)

    # Load metrics configuration
    metrics_config_file = resolve_data_path(eval_config["metrics_reference"])
    logger.debug(f"Loading metrics config from: {metrics_config_file}")
    with open(metrics_config_file, "r") as f:
        metrics_config = json.load(f)

    # Validate metrics if specified
    if only_eval_metrics or config.runs.only_eval_metrics:
        metrics_to_evaluate = only_eval_metrics or config.runs.only_eval_metrics
        valid_metrics = {metric["metric_id"] for metric in metrics_config["metrics"]}
        invalid_metrics = [metric for metric in metrics_to_evaluate if metric not in valid_metrics]
        if invalid_metrics:
            error_msg = f"Invalid metrics specified: {invalid_metrics}. Valid metrics are: {sorted(list(valid_metrics))}"
            logger.error(error_msg)
            raise ValueError(error_msg)

    # Load technique configuration
    technique_config_file = resolve_data_path(eval_config["technique_config_reference"])
    logger.debug(f"Loading technique config from: {technique_config_file}")
    with open(technique_config_file, "r") as f:
        technique_config = yaml.safe_load(f)

    # Load dataset
    dataset = load_dataset(eval_config["dataset_reference"])
    logger.debug(f"Loaded dataset with {len(dataset)} datapoints")

    # Apply exercise limit from config or override
    max_exercises_to_evaluate = max_exercises
    if max_exercises_to_evaluate is None:
        max_exercises_to_evaluate = config.runs.max_exercises_to_evaluate
    if max_exercises_to_evaluate > 0:
        dataset = dataset[:max_exercises_to_evaluate]
        logger.debug(f"Limited dataset to {len(dataset)} datapoints")

    # Filter metrics if specified
    metric_methods = eval_config["metric_methods"]
    if only_eval_metrics or config.runs.only_eval_metrics:
        metrics_to_evaluate = only_eval_metrics or config.runs.only_eval_metrics
        metric_methods = {k: v for k, v in metric_methods.items() if k in metrics_to_evaluate}
        logger.debug(f"Filtered to metrics: {list(metric_methods.keys())}")

    # Initialize results
    evaluations: List[ExerciseEvaluation] = []
    all_errors: List[EvaluationError] = []

    # Process each datapoint
    logger.info(f"Starting evaluation of {len(dataset)} exercises...")
    for datapoint in tqdm(dataset, desc="Evaluating exercises", unit="exercise"):
        exercise_id = datapoint.get("exercise_uuid") or datapoint.get("id")
        logger.debug(f"Evaluating exercise {exercise_id}")

        metric_results, errors = evaluate_datapoint(
            datapoint, metric_methods, technique_config, metrics_config
        )

        evaluations.append(
            ExerciseEvaluation(
                exercise_id=exercise_id,
                metric_results=metric_results,
            )
        )
        all_errors.extend(errors)

    # Create run metadata
    run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_path = Path(eval_config["run_output_folder_path"]) / f"{run_id}.json"
    end_time = datetime.now()
    duration_seconds = (end_time - start_time).total_seconds()
    duration_formatted = format_duration(duration_seconds)

    evaluation_run = EvaluationRun(
        run_id=run_id,
        timestamp=datetime.now().isoformat(),
        duration_seconds=duration_seconds,
        duration_formatted=duration_formatted,
        num_exercises_in_dataset=len(dataset),
        num_exercises_evaluated=len(evaluations),
        num_metrics_evaluated=len(metric_methods),
        num_errors=len(all_errors),
        errors=all_errors,
    )

    # Log error summary if there were any errors
    if all_errors:
        logger.error(
            f"Evaluation completed with {len(all_errors)} errors in {duration_formatted}. Check {output_path} for details."
        )
        error_counts: Dict[str, int] = {}
        for error in all_errors:
            error_type = error.error_type or "UnknownError"
            error_counts[error_type] = error_counts.get(error_type, 0) + 1

        logger.error("Error summary:")
        for error_type, count in error_counts.items():
            logger.error(f"  - {error_type}: {count} occurrences")
    else:
        logger.info(f"Evaluation completed successfully in {duration_formatted}")

    # Create complete output
    return EvaluationOutput(
        evaluation_run=evaluation_run,
        evaluation_config_reference=eval_config_path,
        technique_config_reference=eval_config["technique_config_reference"],
        metrics_reference=eval_config["metrics_reference"],
        dataset_reference=eval_config["dataset_reference"],
        run_output_folder_path=eval_config["run_output_folder_path"],
        evaluations=evaluations,
    )
