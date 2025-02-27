"""Script for continuing evaluation from a previous run."""

import asyncio
import json
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import List, Optional, Set

import click  # type: ignore
from pydantic import BaseModel  # type: ignore

from src.config import config
from src.schemas.dataset_schema import Dataset
from src.utils.evaluation import (
    calculate_tasks_to_run,
    load_and_validate_configs,
    load_previous_successful_tasks,
    run_evaluation_with_task_ids,
)
from src.utils.logger import get_logger
from src.utils.output_writer import OutputWriter
from src.utils.paths import get_output_dir

logger = get_logger(__name__)


def async_command(f):
    """Decorator to run async click commands."""

    @wraps(f)
    def wrapper(*args, **kwargs):
        return asyncio.run(f(*args, **kwargs))

    return wrapper


def print_config_info() -> None:
    """Print current configuration information."""
    logger.info("Current configuration from config.yaml:")
    logger.info(f"  Evaluation config file: {config.evaluation.run.eval_config_file}")
    logger.info(f"  Max exercises: {config.evaluation.run.max_exercises_to_evaluate}")
    logger.info(f"  Only eval metrics: {config.evaluation.run.only_eval_metrics}")
    logger.info(
        f"  Max simultaneous evaluations: {config.evaluation.run.max_simultaneous_evaluations}"
    )


def get_results_folder(folder_name: str) -> Path:
    """Get the path to the results folder.

    Args:
        folder_name: Name of the results folder

    Returns:
        Path to the results folder

    Raises:
        FileNotFoundError: If the folder doesn't exist
    """
    results_folder = get_output_dir() / "results" / folder_name
    if not results_folder.exists():
        raise FileNotFoundError(f"Results folder not found: {results_folder}")
    return results_folder


def load_run_config(results_folder: Path) -> dict:
    """Load the run configuration from a results folder.

    Args:
        results_folder: Path to the results folder

    Returns:
        Run configuration dictionary

    Raises:
        FileNotFoundError: If config.json doesn't exist
        ValueError: If config.json is invalid
    """
    config_file = results_folder / "config.json"
    if not config_file.exists():
        raise FileNotFoundError(f"No config.json found in {results_folder}")

    try:
        with open(config_file, "r") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in config.json: {e}")


@click.command()
@click.argument("results_folder", type=str)
@async_command
async def main(results_folder: str) -> None:
    """Continue evaluation from a previous run.

    Args:
        results_folder: Name of the folder in output/results to continue from
    """
    try:
        # Get results folder path
        results_path = get_results_folder(results_folder)
        logger.info(f"Continuing evaluation from: {results_path}")

        # Load previous run config
        previous_config = load_run_config(results_path)
        logger.info("\nPrevious run configuration:")
        logger.info(f"  Evaluation config: {previous_config['eval_config_path']}")
        logger.info(f"  Max exercises: {previous_config['max_exercises']}")
        logger.info(f"  Only eval metrics: {previous_config['only_eval_metrics']}")

        # Print current config
        print_config_info()

        # Ask for confirmation
        logger.warning(
            "\nPlease verify that your current config.yaml, metrics file, and eval_configs "
            "match those used in the previous run. The values should match unless you "
            "intentionally changed them."
        )
        logger.warning(
            "Hint: Compare the values above with the config.json in the results folder "
            f"({results_path}/config.json)"
        )

        if not click.confirm("Do you want to continue?"):
            logger.info("Aborting.")
            return

        # Load and validate configs
        eval_config, metrics_config, max_exercises, only_eval_metrics = (
            await load_and_validate_configs(
                eval_config_path=config.evaluation.run.eval_config_file,
                max_exercises=config.evaluation.run.max_exercises_to_evaluate,
                only_eval_metrics=config.evaluation.run.only_eval_metrics,
            )
        )

        # Load dataset
        dataset = Dataset.load()
        if max_exercises and max_exercises > 0:
            dataset.entries = dataset.entries[:max_exercises]

        # Calculate all tasks that should run
        all_task_ids, skipped_by_answer_type = await calculate_tasks_to_run(
            eval_config,
            metrics_config,
            dataset,
            max_exercises=max_exercises,
            metrics_to_evaluate=only_eval_metrics,
        )
        logger.info(f"\nTotal tasks that should run: {len(all_task_ids)}")

        if skipped_by_answer_type:
            logger.info("\nExercises skipped by answer type:")
            for answer_type, count in sorted(skipped_by_answer_type.items()):
                logger.info(f"  - {answer_type}: {count} exercises")

        # Load previously successful tasks
        previous_task_ids = await load_previous_successful_tasks(results_path)
        logger.info(f"\nPreviously successful tasks: {len(previous_task_ids)}")

        # Calculate tasks to rerun
        tasks_to_rerun = [task_id for task_id in all_task_ids if task_id not in previous_task_ids]
        logger.info(f"Tasks to rerun: {len(tasks_to_rerun)}")

        # Check for tasks that were successful but are not in current config
        extra_tasks = [task_id for task_id in previous_task_ids if task_id not in all_task_ids]
        if extra_tasks:
            logger.warning(
                f"\nFound {len(extra_tasks)} tasks that were successful in the previous run "
                "but are not present in the current configuration:"
            )
            for task_id in extra_tasks[:5]:  # Show first 5 as example
                logger.warning(f"  - {task_id}")
            if len(extra_tasks) > 5:
                logger.warning(f"  ... and {len(extra_tasks) - 5} more")

        # Ask for confirmation to proceed
        if not click.confirm(f"\nDo you want to rerun {len(tasks_to_rerun)} tasks?"):
            logger.info("Aborting.")
            return

        # Initialize output writer with same folder
        original_timestamp = Path(
            results_path
        ).name  # Get the original timestamp from the folder name
        rerun_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        rerun_folder_name = f"{original_timestamp}_rerun_{rerun_timestamp}"

        output_writer = OutputWriter(is_continuation=True)
        output_writer.timestamp = rerun_folder_name  # Set the new folder name
        output_writer.run_dir = (
            get_output_dir() / "results" / rerun_folder_name
        )  # Set the new run directory
        await output_writer.initialize()

        # Run evaluation with filtered tasks
        output = await run_evaluation_with_task_ids(
            task_ids=tasks_to_rerun,
            eval_config=eval_config,
            metrics_config=metrics_config,
            dataset=dataset,
            output_writer=output_writer,
            eval_config_path=config.evaluation.run.eval_config_file,
            max_exercises=max_exercises,
            only_eval_metrics=only_eval_metrics,
        )

        logger.info(f"\nEvaluation completed in {output.evaluation_run.duration_formatted}")
        logger.info(f"Results written to: {output.run_output_folder_path}")

    except Exception as e:
        logger.error(f"Error during evaluation continuation: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
