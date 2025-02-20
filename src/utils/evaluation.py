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
from pydantic import BaseModel  # type: ignore
from tqdm.asyncio import tqdm  # type: ignore

from src.config import config
from src.evaluation_methods import MethodError, MethodEvaluation
from src.evaluation_methods.registry import get_method
from src.schemas.evaluation_schema import (
    EvaluationOutput,
    EvaluationRun,
    ExerciseEvaluation,
    MethodMetadata,
    MetricResult,
)
from src.utils.exercise_formatting import exercise_to_string
from src.utils.logger import get_logger
from src.utils.output_writer import OutputWriter
from src.utils.paths import get_data_dir, get_dataset_path, get_metric_file_path
from src.utils.task_manager import EvaluationTask, TaskManager, TaskStatus

logger = get_logger(__name__)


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


def load_dataset(dataset_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load the dataset from a JSON file.

    Args:
        dataset_path: Optional path to the dataset JSON file. If not provided, uses default path.

    Returns:
        List of datapoints from the dataset
    """
    path = resolve_data_path(dataset_path) if dataset_path else get_dataset_path()
    with open(path, "r") as f:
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
    exercise_id: str,
    metric_methods: Dict[str, List[Dict[str, Any]]],
    metrics_file_name: str,
    task_manager: TaskManager,
) -> Tuple[List[MetricResult], List[MethodError]]:
    """Evaluate a single datapoint using the specified metrics and techniques.

    Args:
        exercise_id: ID of the exercise to evaluate
        metric_methods: Dictionary mapping metric IDs to their evaluation methods
        metrics_file_name: Name of the metrics file (e.g., 'metrics_002')
        task_manager: TaskManager instance for parallel execution

    Returns:
        Tuple of (metric_results, errors)
    """
    metric_results: List[MetricResult] = []
    errors: List[MethodError] = []

    for metric_id, metric_config_entry in metric_methods.items():
        logger.debug(f"Evaluating metric {metric_id}")

        method_evaluations: List[MethodEvaluation] = []
        current_tasks = []  # Track tasks for current metric

        # Create tasks for each technique
        eval_techniques: List[str] = metric_config_entry.get("eval_techniques", [])
        for technique_id in eval_techniques:
            # Create task
            task_id = f"{exercise_id}_{metric_id}_{technique_id}"

            technique_meta = MethodMetadata(
                exercise_id=exercise_id,
                metric_id=metric_id,
                technique_id=technique_id,
                metrics_file_name=metrics_file_name,
            )

            task = EvaluationTask(
                task_id=task_id,
                technique_meta=technique_meta,
            )

            current_tasks.append(task)  # Add to current metric's tasks
            await task_manager.submit_task(task)

        # Process results for current metric's tasks only
        for task in current_tasks:
            if task.status == TaskStatus.COMPLETED and task.result:
                score = 0.0
                evaluation_details = {}
                if task.result.evaluations and len(task.result.evaluations) > 0:
                    score = task.result.evaluations[0].score
                    evaluation_details = task.result.evaluations[0].evaluation_details

                method_evaluations.append(
                    MethodEvaluation(
                        exercise_id=task.technique_meta.exercise_id,
                        metric_id=task.technique_meta.metric_id,
                        technique_id=task.technique_meta.technique_id,
                        metrics_file_name=task.technique_meta.metrics_file_name,
                        method=task.technique_meta.technique_id.split("/")[0],
                        score=score,
                        evaluation_details=evaluation_details,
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
    dataset: Optional[List[Dict[str, Any]]] = None,
) -> EvaluationOutput:
    """Run an evaluation using the specified configuration.

    Args:
        eval_config_path: Path to the evaluation configuration file
        max_exercises: Maximum number of exercises to evaluate (overrides config)
        only_eval_metrics: List of metrics to evaluate (overrides config)
        dataset: Optional dataset to use instead of loading from config

    Returns:
        Evaluation results

    Raises:
        ValueError: If any of the specified metrics do not exist in the metrics configuration
    """
    start_time = datetime.now()

    # Initialize output writer
    output_writer = OutputWriter()
    await output_writer.initialize()

    # Load evaluation configuration
    eval_config_file = resolve_data_path(eval_config_path)
    logger.debug(f"Loading evaluation config from: {eval_config_file}")
    with open(eval_config_file, "r") as f:
        eval_config = yaml.safe_load(f)

    # Determine max_exercises from command line or config
    max_exercises_to_evaluate = max_exercises
    if max_exercises_to_evaluate is None:
        max_exercises_to_evaluate = config.evaluation.run.max_exercises_to_evaluate

    # Determine metrics to evaluate from command line or config
    metrics_to_evaluate = only_eval_metrics
    if metrics_to_evaluate is None:
        metrics_to_evaluate = config.evaluation.run.only_eval_metrics

    # Write run configuration
    run_config = {
        "eval_config_path": str(eval_config_path),
        "max_exercises": max_exercises_to_evaluate,
        "only_eval_metrics": metrics_to_evaluate,
        "timestamp": output_writer.timestamp,
        "original_config": eval_config,
    }
    await output_writer.write_run_config(run_config)

    # Load metrics configuration
    metrics_file_name = eval_config["metrics_file_name"]
    metrics_config_file = get_metric_file_path(metrics_file_name)
    logger.debug(f"Loading metrics config from: {metrics_config_file}")
    with open(metrics_config_file, "r") as f:
        metrics_config = json.load(f)

    # Get all available metrics from config
    available_metrics = {metric["metric_id"] for metric in metrics_config["metrics"]}

    # Log metric filtering information
    if metrics_to_evaluate:
        # Find metrics that were excluded
        excluded_metrics = available_metrics - set(metrics_to_evaluate)
        if excluded_metrics:
            logger.info(f"Excluded {len(excluded_metrics)} metrics based on only_eval_metrics:")
            for metric in sorted(excluded_metrics):
                logger.info(f"  - {metric}")

        # Find metrics that were requested but not available
        missing_metrics = set(metrics_to_evaluate) - available_metrics
        if missing_metrics:
            logger.warning(
                f"Found {len(missing_metrics)} requested metrics that are not available in the metrics configuration:"
            )
            for metric in sorted(missing_metrics):
                logger.warning(f"  - {metric}")

        # Log metrics that will be included
        included_metrics = available_metrics & set(metrics_to_evaluate)
        if included_metrics:
            logger.info(f"Will evaluate {len(included_metrics)} metrics:")
            for metric in sorted(included_metrics):
                logger.info(f"  - {metric}")
    else:
        logger.info("No metric filtering applied, will evaluate all available metrics:")
        for metric in sorted(available_metrics):
            logger.info(f"  - {metric}")

    # Validate metrics if specified
    if metrics_to_evaluate:
        invalid_metrics = [
            metric for metric in metrics_to_evaluate if metric not in available_metrics
        ]
        if invalid_metrics:
            error_msg = f"Invalid metrics specified: {invalid_metrics}. Valid metrics are: {sorted(list(available_metrics))}"
            logger.error(error_msg)
            raise ValueError(error_msg)

    # Load dataset
    if dataset is not None:
        logger.debug(f"Using provided dataset with {len(dataset)} datapoints")
    else:
        dataset = load_dataset()
        logger.debug(f"Loaded dataset with {len(dataset)} datapoints")

    # Apply exercise limit from config or override
    if max_exercises_to_evaluate and max_exercises_to_evaluate > 0:
        dataset = dataset[:max_exercises_to_evaluate]
        logger.debug(f"Limited dataset to {len(dataset)} datapoints")

    # Filter metrics if specified
    metric_methods = eval_config["metric_methods"]
    if metrics_to_evaluate:
        metric_methods = {k: v for k, v in metric_methods.items() if k in metrics_to_evaluate}
        logger.debug(f"Filtered to metrics: {list(metric_methods.keys())}")

    # Initialize results
    evaluations: List[ExerciseEvaluation] = []
    all_errors: List[MethodError] = []

    # Initialize TaskManager with output writer
    task_manager = TaskManager(output_writer=output_writer)

    # Calculate total number of tasks
    total_tasks = 0
    for _ in dataset:  # Changed from 'datapoint' to '_' as it's unused
        for _, metric_config_entry in metric_methods.items():  # Changed from 'metric_id' to '_'
            total_tasks += len(metric_config_entry.get("eval_techniques", []))

    try:
        # Create progress bar for total tasks
        pbar = tqdm(
            total=total_tasks,
            desc="Starting evaluation",
            unit="task",
            dynamic_ncols=True,
            miniters=1,  # Update at least every iteration
            position=0,
            leave=True,
            ncols=120,  # Fixed width to prevent jumping
            smoothing=0,  # Disable smoothing for more accurate updates
        )

        # Process each datapoint
        logger.info(f"Starting evaluation of {len(dataset)} exercises...")
        for datapoint in dataset:
            # Extract the exercise ID from the datapoint
            exercise_id = (
                datapoint.get("exercise_uuid")
                or datapoint.get("id")
                or datapoint.get("exercise", {}).get("uuid")
                or datapoint.get("uuid")
            )
            if not exercise_id:
                logger.error("No exercise ID found in datapoint")
                all_errors.append(
                    MethodError(
                        exercise_id="unknown",
                        method_id="data_validation",
                        error_message="No exercise ID found in datapoint",
                        error_type="DataValidationError",
                        error_details={"datapoint_keys": list(datapoint.keys())},
                        method_meta=MethodMetadata(
                            exercise_id="unknown",
                            metric_id="data_validation",
                            technique_id="data_validation",
                            metrics_file_name=metrics_file_name,
                        ),
                    )
                )
                continue

            logger.debug(f"Evaluating exercise {exercise_id}")

            metric_results, errors = await evaluate_datapoint(
                exercise_id=exercise_id,
                metric_methods=metric_methods,
                metrics_file_name=metrics_file_name,
                task_manager=task_manager,
            )

            evaluations.append(
                ExerciseEvaluation(
                    exercise_id=exercise_id,
                    metric_results=metric_results,
                )
            )
            all_errors.extend(errors)

        # Process all tasks with progress updates
        async def update_progress():
            """Update progress bar based on completed tasks."""
            try:
                while True:
                    # Count current status
                    completed = 0
                    failed = 0
                    for task in task_manager.tasks.values():
                        if task.status == TaskStatus.COMPLETED:
                            completed += 1
                        elif task.status == TaskStatus.FAILED:
                            failed += 1

                    total_done = completed + failed

                    # Update progress bar
                    if total_done > 0:  # Only update if we have progress
                        success_rate = (completed / total_done) * 100
                        desc = f"Progress: {completed}/{total_tasks} done"
                        if failed > 0:
                            desc += f" ({failed} failed, {success_rate:.0f}% success)"
                    else:
                        desc = "Starting evaluation"

                    # Update progress bar
                    pbar.set_description(desc)
                    if total_done > pbar.n:  # Only update if we have new progress
                        pbar.update(total_done - pbar.n)

                    # Break if all tasks are done
                    if total_done >= total_tasks:
                        break

                    await asyncio.sleep(1)  # Update every 100ms
            except Exception as exc:  # Changed from 'e' to 'exc' and using it
                logger.error(f"Error in progress updater: {exc}")  # Using the exception
                raise

        # Start progress updater
        progress_task = asyncio.create_task(update_progress())

        try:
            # Process tasks
            await task_manager.process_tasks(get_method)

            # Wait for progress updater to finish
            await progress_task
        except Exception as exc:  # Changed from 'e' to 'exc' and using it
            # Cancel progress updater if main task fails
            progress_task.cancel()
            logger.error(f"Task processing failed: {exc}")  # Using the exception
            raise
        finally:
            # Always ensure the progress bar is closed
            pbar.close()

    except Exception as exc:  # Changed from 'e' to 'exc' and using it
        logger.error(f"Error during evaluation: {exc}", exc_info=True)
        raise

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
        technique_config_reference="",  # No longer using external technique config
        metrics_file_name=eval_config["metrics_file_name"],
        dataset_reference=str(get_dataset_path()),  # Use default dataset path
        run_output_folder_path=str(output_writer.run_dir),  # Use the new output directory
        evaluations=evaluations,
    )
