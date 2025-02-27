"""Evaluation functionality for exercise evaluation pipeline."""

import asyncio
import json
import logging
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import aiofiles
import click
import yaml
from pydantic import BaseModel  # type: ignore
from tqdm.asyncio import tqdm  # type: ignore

from src.config import config
from src.evaluation_methods import MethodError, MethodEvaluation
from src.evaluation_methods.registry import get_method
from src.schemas.dataset_schema import Dataset, NumericalExercise, RadiobuttonExercise
from src.schemas.eval_config_schema import EvaluationConfig, MethodEvaluationConfig
from src.schemas.evaluation_schema import (
    EvaluationOutput,
    EvaluationRun,
    ExerciseEvaluation,
    MethodMetadata,
    MetricResult,
    TechniqueId,
)
from src.schemas.metric_config_schema import MetricsConfig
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
    dataset = Dataset.load()
    return [entry.dict() for entry in dataset.entries]


def prepare_technique_data(
    exercise: Union[NumericalExercise, RadiobuttonExercise],
    metric_config: Dict[str, Any],
) -> Dict[str, Any]:
    """Prepare technique data for evaluation.

    Args:
        exercise: Exercise object to evaluate
        metric_config: Configuration for the metric

    Returns:
        Dictionary containing technique data
    """
    return {
        "exercise_string": exercise.to_string(),  # Convert exercise to string format
        "metric_short_title": metric_config.get("short_title", ""),
        "metric_rating_guidelines": metric_config.get("rating", ""),
        "metric_examples": metric_config.get("examples", ""),
        "metric_rating_clarifications": metric_config.get(
            "rating_clarifications_and_guidelines", ""
        ),
    }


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


async def load_and_validate_configs(
    eval_config_path: str,
    max_exercises: Optional[int] = None,
    only_eval_metrics: Optional[List[str]] = None,
) -> Tuple[EvaluationConfig, MetricsConfig, int, Optional[List[str]]]:
    """Load and validate evaluation and metrics configurations.

    Args:
        eval_config_path: Path to the evaluation configuration file
        max_exercises: Maximum number of exercises to evaluate (overrides config)
        only_eval_metrics: List of metrics to evaluate (overrides config)

    Returns:
        Tuple containing:
        - Evaluation configuration
        - Metrics configuration
        - Maximum exercises to evaluate
        - List of metrics to evaluate

    Raises:
        ValueError: If any of the specified metrics do not exist
    """
    # Load evaluation configuration
    eval_config_name = Path(eval_config_path).stem
    eval_config = EvaluationConfig.load(eval_config_name)

    # Determine max_exercises from command line or config
    max_exercises_to_evaluate = max_exercises
    if max_exercises_to_evaluate is None:
        max_exercises_to_evaluate = config.evaluation.run.max_exercises_to_evaluate

    # Determine metrics to evaluate from command line or config
    metrics_to_evaluate = only_eval_metrics
    if metrics_to_evaluate is None:
        metrics_to_evaluate = config.evaluation.run.only_eval_metrics

    # Load metrics configuration
    metrics_file_name = eval_config.metrics_file_name
    metrics_config = MetricsConfig.load(metrics_file_name)
    logger.debug(f"Loaded metrics config version {metrics_config.version}")

    # Get metrics from eval config and available metrics from metrics config
    eval_config_metrics = set(eval_config.get_all_metrics_present())
    available_metrics = metrics_config.get_available_metrics()

    # Log metric filtering information
    if metrics_to_evaluate:
        logger.info("\nRequested metrics to evaluate:")
        for metric in sorted(metrics_to_evaluate):
            logger.info(f"  - {metric}")

        # Check for requested metrics not in eval config
        not_in_eval_config = set(metrics_to_evaluate) - eval_config_metrics
        if not_in_eval_config:
            logger.warning(
                f"\nFound {len(not_in_eval_config)} requested metrics that are not present in the evaluation config:"
            )
            for metric in sorted(not_in_eval_config):
                logger.warning(f"  - {metric}")

        # Check for requested metrics not available in metrics config
        not_in_metrics_config = set(metrics_to_evaluate) - available_metrics
        if not_in_metrics_config:
            logger.warning(
                f"\nFound {len(not_in_metrics_config)} requested metrics that are not available in the metrics configuration:"
            )
            for metric in sorted(not_in_metrics_config):
                logger.warning(f"  - {metric}")

        # Calculate metrics that will actually be evaluated
        metrics_to_evaluate_final = (
            set(metrics_to_evaluate) & eval_config_metrics & available_metrics
        )
        logger.info(f"\nWill evaluate {len(metrics_to_evaluate_final)} metrics:")
        for metric in sorted(metrics_to_evaluate_final):
            logger.info(f"  - {metric}")

    else:
        # When no specific metrics requested, use all metrics from eval config
        metrics_to_evaluate_final = eval_config_metrics & available_metrics
        logger.info(
            "\nNo metric filtering applied, will evaluate all metrics from evaluation config:"
        )
        for metric in sorted(metrics_to_evaluate_final):
            logger.info(f"  - {metric}")

        # Warn about any metrics in eval config that aren't available
        not_available = eval_config_metrics - available_metrics
        if not_available:
            logger.warning(
                f"\nFound {len(not_available)} metrics in evaluation config that are not available in metrics configuration:"
            )
            for metric in sorted(not_available):
                logger.warning(f"  - {metric}")

    # Validate final metrics list
    if not metrics_to_evaluate_final:
        error_msg = "No valid metrics to evaluate after filtering"
        logger.error(error_msg)
        raise ValueError(error_msg)

    return eval_config, metrics_config, max_exercises_to_evaluate, list(metrics_to_evaluate_final)


async def calculate_tasks_to_run(
    eval_config: EvaluationConfig,
    metrics_config: MetricsConfig,
    dataset: Dataset,
    max_exercises: Optional[int] = None,
    metrics_to_evaluate: Optional[List[str]] = None,
) -> Tuple[List[str], Dict[str, int]]:
    """Calculate all task IDs that should be run based on current config.

    Args:
        eval_config: Evaluation configuration
        metrics_config: Metrics configuration
        dataset: Dataset to evaluate
        max_exercises: Maximum number of exercises to evaluate
        metrics_to_evaluate: Optional list of metrics to evaluate

    Returns:
        Tuple containing:
        - List of task IDs that should be run
        - Dictionary mapping answer types to number of skipped exercises
    """
    task_ids = []
    skipped_by_answer_type: Dict[str, int] = {}

    # Limit number of exercises if specified
    entries = dataset.entries
    if max_exercises and max_exercises > 0:
        entries = entries[:max_exercises]

    # Calculate tasks for each exercise
    logger.info("\nCalculating tasks to run...")
    with tqdm(
        total=len(entries),
        desc="Calculating tasks",
        unit="exercise",
        dynamic_ncols=True,
        miniters=1,
        position=0,
        leave=True,
    ) as pbar:
        for entry in entries:
            exercise_id = str(entry.exercise_id)
            exercise_answer_type = entry.exercise.answer_type

            # Track metrics that were skipped for this exercise
            metrics_skipped_for_exercise = False

            # Check each metric
            for metric_id, method_config in eval_config.method_evaluation_configs.items():
                # Skip if metric not in metrics_to_evaluate
                if metrics_to_evaluate and metric_id not in metrics_to_evaluate:
                    continue

                # Check if this metric applies to this exercise's answer type
                valid_answer_types = metrics_config.get_metric_answer_types(metric_id)
                if exercise_answer_type not in valid_answer_types:
                    metrics_skipped_for_exercise = True
                    continue

                # Add task for each technique
                for technique_id in method_config.eval_techniques:
                    task_id = f"{exercise_id}_{metric_id}_{technique_id}"
                    task_ids.append(task_id)

            # If any metrics were skipped for this exercise, increment the counter
            if metrics_skipped_for_exercise:
                if exercise_answer_type not in skipped_by_answer_type:
                    skipped_by_answer_type[exercise_answer_type] = 0
                skipped_by_answer_type[exercise_answer_type] += 1

            # Update progress bar with task count
            pbar.set_description(f"Calculating tasks (found {len(task_ids)} so far)")
            pbar.update(1)

    return task_ids, skipped_by_answer_type


async def load_previous_successful_tasks(results_folder: Path) -> Set[str]:
    """Load task IDs from successful_tasks.jsonl in the results folder.

    Args:
        results_folder: Path to the results folder

    Returns:
        Set of successful task IDs

    Raises:
        FileNotFoundError: If successful_tasks.jsonl doesn't exist
    """
    successful_tasks_file = results_folder / "successful_tasks.jsonl"
    if not successful_tasks_file.exists():
        raise FileNotFoundError(f"No successful_tasks.jsonl found in {results_folder}")

    successful_task_ids = set()

    # Read the entire file content
    with open(successful_tasks_file, "r") as f:
        content = f.read()

    # Split on newlines and try to parse each potential JSON object
    current_json = ""
    for line in content.split("\n"):
        current_json += line

        try:
            # Try to parse the accumulated JSON
            task_data = json.loads(current_json)
            successful_task_ids.add(task_data["task_id"])
            # Reset for next JSON object
            current_json = ""
        except json.JSONDecodeError:
            # If we can't parse it yet, it might be a multi-line JSON object
            # Just continue accumulating lines
            continue
        except KeyError as e:
            logger.warning(f"Missing task_id in JSON object: {e}")
            current_json = ""
            continue

    return successful_task_ids


async def run_evaluation_with_task_ids(
    task_ids: List[str],
    eval_config: EvaluationConfig,
    metrics_config: MetricsConfig,
    dataset: Dataset,
    output_writer: OutputWriter,
    eval_config_path: Optional[str] = None,
    max_exercises: Optional[int] = None,
    only_eval_metrics: Optional[List[str]] = None,
) -> EvaluationOutput:
    """Run evaluation for specific task IDs.

    Args:
        task_ids: List of task IDs to evaluate
        eval_config: Evaluation configuration
        metrics_config: Metrics configuration
        dataset: Dataset to evaluate
        output_writer: Output writer for results
        eval_config_path: Optional path to eval config (for run config)
        max_exercises: Optional max exercises (for run config)
        only_eval_metrics: Optional metrics list (for run config and filtering)

    Returns:
        Evaluation output
    """
    start_time = datetime.now()

    # Step 1: Initial Setup and Config Writing
    if eval_config_path:
        # Get actual values for max_exercises and only_eval_metrics from config if not provided
        actual_max_exercises = (
            max_exercises
            if max_exercises is not None
            else config.evaluation.run.max_exercises_to_evaluate
        )
        actual_only_eval_metrics = (
            only_eval_metrics
            if only_eval_metrics is not None
            else config.evaluation.run.only_eval_metrics
        )

        run_config = {
            "eval_config_path": str(eval_config_path),
            "max_exercises": actual_max_exercises,
            "only_eval_metrics": actual_only_eval_metrics,
            "timestamp": output_writer.timestamp,
            "original_config": eval_config.model_dump(),
        }
        await output_writer.write_run_config(run_config)

    # Write task IDs to file for reference
    await output_writer.write_task_ids(task_ids)

    # Initialize results
    evaluations: List[ExerciseEvaluation] = []
    all_errors: List[MethodError] = []
    metric_results_by_exercise: Dict[str, List[MetricResult]] = {}

    # Get metrics file name
    metrics_file_name = eval_config.metrics_file_name

    # Initialize TaskManager with output writer
    task_manager = TaskManager(output_writer=output_writer)

    # Create progress bar
    total_tasks = len(task_ids)
    logger.info(f"Processing {total_tasks} tasks...")

    with tqdm(
        total=total_tasks,
        desc="Starting evaluation",
        unit="task",
        dynamic_ncols=True,
        miniters=1,
        position=0,
        leave=True,
        ncols=120,
        smoothing=0,
    ) as pbar:
        # Progress updater function
        async def update_progress():
            try:
                while True:
                    completed = 0
                    failed = 0
                    skipped = 0
                    for task in task_manager.tasks.values():
                        if task.status == TaskStatus.COMPLETED:
                            completed += 1
                        elif task.status == TaskStatus.FAILED:
                            failed += 1
                        elif task.status == TaskStatus.SKIPPED:
                            skipped += 1

                    total_done = completed + failed + skipped

                    # Update progress bar
                    if total_done > 0:  # Only update if we have progress
                        success_rate = (completed / total_done) * 100
                        desc = f"Progress: {total_done}/{total_tasks} done"
                        if failed > 0 or skipped > 0:
                            desc += f" ({completed} completed, {failed} failed, {skipped} skipped, {success_rate:.0f}% success)"
                    else:
                        desc = "Starting evaluation"

                    pbar.set_description(desc)
                    if total_done > pbar.n:  # Only update if we have new progress
                        pbar.update(total_done - pbar.n)

                    # Break if all tasks are done
                    if total_done >= total_tasks:
                        break

                    await asyncio.sleep(1)  # Update every second
            except Exception as exc:
                logger.error(f"Error in progress updater: {exc}")
                raise

        try:
            # Group tasks by exercise_id
            tasks_by_exercise: Dict[str, List[str]] = {}
            for task_id in task_ids:
                exercise_id = task_id.split("_")[0]
                if exercise_id not in tasks_by_exercise:
                    tasks_by_exercise[exercise_id] = []
                tasks_by_exercise[exercise_id].append(task_id)

            # Process each exercise's tasks
            for exercise_id, exercise_tasks in tasks_by_exercise.items():
                # Exercise validation
                exercise_entry = dataset.get_exercise_by_id(exercise_id)
                if not exercise_entry:
                    error = MethodError(
                        exercise_id=exercise_id,
                        method_id="data_validation",
                        error_message=f"Exercise {exercise_id} not found in dataset",
                        error_type="DataValidationError",
                        method_meta=MethodMetadata(
                            exercise_id=exercise_id,
                            metric_id="data_validation",
                            technique_id="data_validation",
                            metrics_file_name=metrics_file_name,
                        ),
                    )
                    all_errors.append(error)
                    continue

                exercise_answer_type = exercise_entry.exercise.answer_type

                # Initialize metric results for this exercise
                if exercise_id not in metric_results_by_exercise:
                    metric_results_by_exercise[exercise_id] = []

                # Create tasks for this exercise
                for task_id in exercise_tasks:
                    # Parse task ID components
                    parts = task_id.split("_")
                    if len(parts) < 3:
                        logger.warning(f"Invalid task ID format: {task_id}")
                        continue

                    metric_id = parts[1]
                    technique_id = "_".join(parts[2:])

                    # Answer type validation
                    valid_answer_types = metrics_config.get_metric_answer_types(metric_id)
                    if exercise_answer_type not in valid_answer_types:
                        if not hasattr(task_manager, "skipped_answer_types"):
                            task_manager.skipped_answer_types = {}
                        if exercise_answer_type not in task_manager.skipped_answer_types:
                            task_manager.skipped_answer_types[exercise_answer_type] = 0
                        task_manager.skipped_answer_types[exercise_answer_type] += 1
                        continue

                    # Create and submit task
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
                    await task_manager.submit_task(task)

            # Start progress updater
            progress_task = asyncio.create_task(update_progress())

            try:
                # Process all tasks
                await task_manager.process_tasks(get_method)

                # Process results
                for task in task_manager.tasks.values():
                    exercise_id = task.technique_meta.exercise_id
                    metric_id = task.technique_meta.metric_id

                    if task.status == TaskStatus.COMPLETED and task.result:
                        score = 0.0
                        evaluation_details = {}
                        if task.result.evaluations and len(task.result.evaluations) > 0:
                            score = task.result.evaluations[0].score
                            evaluation_details = task.result.evaluations[0].evaluation_details

                        technique_id = TechniqueId.parse(task.technique_meta.technique_id)

                        method_eval = MethodEvaluation(
                            exercise_id=task.technique_meta.exercise_id,
                            metric_id=task.technique_meta.metric_id,
                            technique_id=task.technique_meta.technique_id,
                            metrics_file_name=task.technique_meta.metrics_file_name,
                            method=technique_id.method_name,
                            score=score,
                            evaluation_details=evaluation_details,
                        )

                        # Find or create MetricResult
                        metric_result = next(
                            (
                                mr
                                for mr in metric_results_by_exercise[exercise_id]
                                if mr.metric_id == metric_id
                            ),
                            None,
                        )
                        if metric_result is None:
                            metric_result = MetricResult(metric_id=metric_id, evaluations=[])
                            metric_results_by_exercise[exercise_id].append(metric_result)

                        metric_result.evaluations.append(method_eval)

                    elif task.status == TaskStatus.FAILED and task.error:
                        all_errors.append(task.error)

                # Wait for progress updater to finish
                await progress_task
            except Exception as exc:
                progress_task.cancel()
                logger.error(f"Task processing failed: {exc}")
                raise
            finally:
                pbar.close()

        except Exception as exc:
            logger.error(f"Error during evaluation: {exc}", exc_info=True)
            raise

    # Create final evaluation objects
    for exercise_id, metric_results in metric_results_by_exercise.items():
        evaluations.append(
            ExerciseEvaluation(exercise_id=exercise_id, metric_results=metric_results)
        )

    # Log summary of skipped exercises
    if hasattr(task_manager, "skipped_answer_types") and task_manager.skipped_answer_types:
        logger.warning("Summary of skipped exercises by answer type:")
        for answer_type, count in task_manager.skipped_answer_types.items():
            logger.warning(f"  - {answer_type}: {count} exercises skipped")

    # Create run metadata
    run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_path = eval_config.output_path / f"{run_id}.json"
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
        num_metrics_evaluated=len(eval_config.metrics),
        num_errors=len(all_errors),
        errors=all_errors,
    )

    # Write evaluation stats
    stats_data = {
        "evaluation_run": evaluation_run.model_dump(),
        "timestamp": datetime.now().isoformat(),
    }
    await output_writer.write_evaluation_stats(stats_data)

    # Log error summary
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

    return EvaluationOutput(
        evaluation_run=evaluation_run,
        evaluation_config_reference=str(eval_config.output_path),
        technique_config_reference="",
        metrics_file_name=eval_config.metrics_file_name,
        dataset_reference=str(get_dataset_path()),
        run_output_folder_path=str(output_writer.run_dir),
        evaluations=evaluations,
    )


async def run_evaluation(
    eval_config_path: str,
    max_exercises: Optional[int] = None,
    only_eval_metrics: Optional[List[str]] = None,
) -> EvaluationOutput:
    """Run evaluation with the specified configuration.

    Args:
        eval_config_path: Path to evaluation configuration file
        max_exercises: Maximum number of exercises to evaluate (overrides config)
        only_eval_metrics: List of metrics to evaluate (overrides config)

    Returns:
        Evaluation output
    """
    # Load and validate configurations
    eval_config, metrics_config, max_exercises_to_evaluate, metrics_to_evaluate = (
        await load_and_validate_configs(
            eval_config_path=eval_config_path,
            max_exercises=max_exercises,
            only_eval_metrics=only_eval_metrics,
        )
    )

    # Load dataset
    dataset = Dataset.load()
    total_exercises = len(dataset)
    logger.info(f"\nDataset loaded with {total_exercises} exercises")

    # Calculate all tasks to run
    task_ids, skipped_by_answer_type = await calculate_tasks_to_run(
        eval_config=eval_config,
        metrics_config=metrics_config,
        dataset=dataset,
        max_exercises=max_exercises_to_evaluate,
        metrics_to_evaluate=metrics_to_evaluate,
    )

    # Log task summary and ask for confirmation
    logger.info("\nEvaluation Summary:")
    logger.info(f"  Config file: {eval_config_path}")
    logger.info(f"  Total exercises in dataset: {total_exercises}")
    if max_exercises_to_evaluate and max_exercises_to_evaluate > 0:
        logger.info(f"  Limited to first {max_exercises_to_evaluate} exercises")
    logger.info(f"  Total tasks to run: {len(task_ids)}")

    # Log skipped exercises by answer type if any
    if skipped_by_answer_type:
        logger.info("\nExercises skipped by answer type:")
        for answer_type, count in sorted(skipped_by_answer_type.items()):
            logger.info(f"  - {answer_type}: {count} exercises")

    # Ask for confirmation
    if not click.confirm("\nDo you want to proceed with the evaluation?"):
        logger.info("Aborting evaluation.")
        sys.exit(0)

    # Initialize output writer
    output_writer = OutputWriter()
    await output_writer.initialize()

    # Run evaluation with all tasks
    return await run_evaluation_with_task_ids(
        task_ids=task_ids,
        eval_config=eval_config,
        metrics_config=metrics_config,
        dataset=dataset,
        output_writer=output_writer,
        eval_config_path=eval_config_path,
        max_exercises=max_exercises,
        only_eval_metrics=only_eval_metrics,
    )
