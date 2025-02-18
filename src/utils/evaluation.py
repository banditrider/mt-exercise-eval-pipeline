"""Evaluation functionality for exercise evaluation pipeline."""

import asyncio
import json
import logging
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml
from pydantic import BaseModel
from tqdm import tqdm

from src.config import config
from src.evaluation_methods.registry import get_method
from src.utils.exercise_formatting import exercise_to_string
from src.utils.logger import get_logger
from src.utils.paths import get_data_dir
from src.utils.shared_models import EvaluationError, MethodEvaluation, MetricResult
from src.utils.task_manager import EvaluationTask, TaskManager, TaskStatus

logger = get_logger(__name__)


class ExerciseEvaluation(BaseModel):
    """Model for exercise evaluation results."""

    exercise_id: str
    metric_results: List[MetricResult]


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


async def evaluate_datapoint(
    exercise: Dict[str, Any],
    metric_methods: Dict[str, List[Dict[str, Any]]],
    technique_config: Dict[str, Any],
    metrics_config: Dict[str, Any],
    task_manager: Optional[TaskManager] = None,
) -> Tuple[List[MetricResult], List[EvaluationError]]:
    """Evaluate a single datapoint using the specified metrics and techniques.

    Args:
        exercise: The exercise data to evaluate
        metric_methods: Dictionary mapping metric IDs to their evaluation methods
        technique_config: Configuration for evaluation techniques
        metrics_config: Configuration for metrics
        task_manager: Optional TaskManager instance for parallel execution

    Returns:
        Tuple of (metric_results, errors)
    """
    exercise_id = (
        exercise.get("exercise_uuid")
        or exercise.get("id")
        or exercise.get("exercise", {}).get("uuid")
        or exercise.get("uuid")
    )
    if not exercise_id:
        raise ValueError("No exercise ID found in exercise data")
    metric_results: List[MetricResult] = []
    errors: List[EvaluationError] = []

    for metric_id, metric_config_entry in metric_methods.items():
        logger.debug(f"Evaluating metric {metric_id}")

        # Get metric configuration
        metric_config = next(
            (m for m in metrics_config["metrics"] if m["metric_id"] == metric_id), None
        )
        if not metric_config:
            logger.error(f"No configuration found for metric {metric_id}")
            continue

        method_evaluations: List[MethodEvaluation] = []
        current_tasks = []  # Track tasks for current metric

        # Create tasks for each technique
        eval_techniques: List[str] = metric_config_entry.get("eval_techniques", [])
        for technique_id in eval_techniques:
            # Get technique configuration
            if technique_id not in technique_config["techniques"]:
                logger.error(f"No configuration found for technique {technique_id}")
                continue

            technique = technique_config["techniques"][technique_id]
            technique_name = technique["method"]

            # Prepare technique data
            technique_data = prepare_technique_data(exercise, metric_config)

            # Create tasks for each model
            for model in technique["config"]["models"]:
                task_id = f"{exercise_id}_{metric_id}_{technique_id}_{model}"

                task = EvaluationTask(
                    task_id=task_id,
                    exercise_id=exercise_id,
                    metric_id=metric_id,
                    technique_id=technique_id,
                    exercise_data=exercise,
                    technique_data=technique_data,
                    technique_config={
                        "method": technique_name,
                        "config": {**technique["config"], "model": model},
                    },
                    metric_config=metric_config,
                )

                if task_manager:
                    current_tasks.append(task)  # Add to current metric's tasks
                    await task_manager.submit_task(task)
                else:
                    # Execute synchronously if no task manager
                    try:
                        method = get_method(technique_name)
                        score, metadata = await method.evaluate(
                            technique_config=task.technique_config,
                            exercise_data=task.exercise_data,
                            technique_data=task.technique_data,
                            metric_config=task.metric_config,
                        )

                        method_evaluations.append(
                            MethodEvaluation(
                                method=technique_name,
                                technique_id=technique_id,
                                score=score,
                                technique_metadata=metadata,
                            )
                        )

                    except Exception as e:
                        error_msg = str(e)
                        logger.error(
                            f"Error evaluating {metric_id} with {technique_id}: {error_msg}"
                        )
                        logger.debug(f"Exercise content: {json.dumps(exercise, indent=2)}")

                        # Get traceback if available
                        tb_str = None
                        if sys.exc_info()[2] is not None:
                            tb_str = "".join(traceback.format_exception(*sys.exc_info()))

                        error_message = (
                            error_msg if tb_str is None else f"{error_msg}\n\nTraceback:\n{tb_str}"
                        )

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

        if task_manager and current_tasks:
            # Wait for current metric's tasks to complete
            await task_manager.wait_for_completion()

            # Process results for current metric's tasks only
            for task in current_tasks:
                if task.status == TaskStatus.COMPLETED and task.result:
                    score = 0.0
                    metadata = {}
                    if task.result.evaluations and len(task.result.evaluations) > 0:
                        score = task.result.evaluations[0].score
                        metadata = task.result.evaluations[0].technique_metadata

                    method_evaluations.append(
                        MethodEvaluation(
                            method=task.technique_config["method"],
                            technique_id=task.technique_id,
                            score=score,
                            technique_metadata=metadata,
                        )
                    )
                elif task.status == TaskStatus.FAILED and task.error:
                    errors.append(task.error)

        # Add metric result if we have evaluations
        if method_evaluations:
            metric_results.append(
                MetricResult(
                    metric_id=metric_id,
                    evaluations=method_evaluations,
                )
            )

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


async def run_evaluation(
    eval_config_path: str,
    max_exercises: Optional[int] = None,
    only_eval_metrics: Optional[List[str]] = None,
    max_concurrent_tasks: int = 20,
    batch_size: int = 100,
    dataset: Optional[List[Dict[str, Any]]] = None,
) -> EvaluationOutput:
    """Run an evaluation using the specified configuration.

    Args:
        eval_config_path: Path to the evaluation configuration file
        max_exercises: Maximum number of exercises to evaluate (overrides config)
        only_eval_metrics: List of metrics to evaluate (overrides config)
        max_concurrent_tasks: Maximum number of concurrent tasks (default: 20)
        batch_size: Size of task batches (default: 100)
        dataset: Optional dataset to use instead of loading from config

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
    if only_eval_metrics or config.evaluation.run.only_eval_metrics:
        metrics_to_evaluate = only_eval_metrics or config.evaluation.run.only_eval_metrics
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
    if dataset is not None:
        logger.debug(f"Using provided dataset with {len(dataset)} datapoints")
    else:
        dataset = load_dataset(eval_config["dataset_reference"])
        logger.debug(f"Loaded dataset with {len(dataset)} datapoints")

    # Apply exercise limit from config or override
    max_exercises_to_evaluate = max_exercises
    if max_exercises_to_evaluate is None:
        max_exercises_to_evaluate = config.evaluation.run.max_exercises_to_evaluate
    if max_exercises_to_evaluate > 0:
        dataset = dataset[:max_exercises_to_evaluate]
        logger.debug(f"Limited dataset to {len(dataset)} datapoints")

    # Filter metrics if specified
    metric_methods = eval_config["metric_methods"]
    if only_eval_metrics or config.evaluation.run.only_eval_metrics:
        metrics_to_evaluate = only_eval_metrics or config.evaluation.run.only_eval_metrics
        metric_methods = {k: v for k, v in metric_methods.items() if k in metrics_to_evaluate}
        logger.debug(f"Filtered to metrics: {list(metric_methods.keys())}")

    # Initialize results
    evaluations: List[ExerciseEvaluation] = []
    all_errors: List[EvaluationError] = []

    # Initialize TaskManager
    task_manager = TaskManager(max_concurrent_tasks=max_concurrent_tasks, batch_size=batch_size)
    process_task = asyncio.create_task(task_manager.process_tasks(get_method))

    try:
        # Process each datapoint
        logger.info(f"Starting evaluation of {len(dataset)} exercises...")
        for datapoint in tqdm(dataset, desc="Evaluating exercises", unit="exercise"):
            exercise_id = (
                datapoint.get("exercise_uuid")
                or datapoint.get("id")
                or datapoint.get("exercise", {}).get("uuid")
                or datapoint.get("uuid")
            )
            logger.debug(f"Evaluating exercise {exercise_id}")

            # Extract the exercise content from the datapoint
            exercise = datapoint.get("exercise")
            if not exercise:
                logger.error(f"No exercise content found in datapoint {exercise_id}")
                all_errors.append(
                    EvaluationError(
                        exercise_id=exercise_id,
                        method_id="data_validation",
                        error_message="No exercise content found in datapoint",
                        error_type="DataValidationError",
                        error_details={"datapoint_keys": list(datapoint.keys())},
                    )
                )
                continue

            metric_results, errors = await evaluate_datapoint(
                exercise, metric_methods, technique_config, metrics_config, task_manager
            )

            evaluations.append(
                ExerciseEvaluation(
                    exercise_id=exercise_id,
                    metric_results=metric_results,
                )
            )
            all_errors.extend(errors)

        # Wait for all tasks to complete
        logger.info("Waiting for remaining tasks to complete...")
        await task_manager.wait_for_completion()

    finally:
        # Clean up task manager
        process_task.cancel()
        try:
            await process_task
        except asyncio.CancelledError:
            pass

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
