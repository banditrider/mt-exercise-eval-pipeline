"""Main script for running exercise evaluations."""

import json
import os
from datetime import datetime
from functools import wraps
from pathlib import Path

import click  # type: ignore
from pydantic import BaseModel  # type: ignore

from src.config import config
from src.utils.evaluation import run_evaluation
from src.utils.logger import get_logger
from src.utils.paths import get_data_dir

logger = get_logger(__name__)


def async_command(f):
    """Decorator to run async click commands."""

    @wraps(f)
    def wrapper(*args, **kwargs):
        import asyncio

        return asyncio.run(f(*args, **kwargs))

    return wrapper


def save_evaluation_output(output: BaseModel, output_dir: str) -> None:
    """Save evaluation output to a JSON file.

    Args:
        output: Evaluation output to save
        output_dir: Directory to save the output in
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Save evaluation stats
    stats_path = Path(output_dir) / "evaluation_stats.json"
    stats_data = {
        "evaluation_run": output.evaluation_run.model_dump(),
        "timestamp": datetime.now().isoformat(),
    }
    with open(stats_path, "w") as f:
        json.dump(stats_data, f, indent=2)

    logger.info(f"Saved evaluation stats to {stats_path}")


@click.command()
@click.option(
    "--eval-config",
    default=None,
    help="Path to evaluation configuration file (relative to data directory). If not provided, uses the value from config.yaml.",
)
@click.option(
    "--max-exercises",
    type=int,
    default=None,
    help="Maximum number of exercises to evaluate (overrides config)",
)
@click.option(
    "--metrics",
    multiple=True,
    help="Specific metrics to evaluate (overrides config)",
)
@async_command
async def main(eval_config: str | None, max_exercises: int, metrics: tuple[str, ...]) -> None:
    """Run exercise evaluation with the specified configuration.

    Args:
        eval_config: Path to evaluation configuration file (relative to data directory)
        max_exercises: Maximum number of exercises to evaluate
        metrics: Specific metrics to evaluate
    """
    try:
        logger.info("Starting evaluation run...")

        # Use eval_config from command line or config.yaml
        eval_config_path = eval_config or config.evaluation.run.eval_config_file
        logger.info(f"Using evaluation config: {eval_config_path}")

        if max_exercises:
            logger.info(f"Limiting to {max_exercises} exercises")
        if metrics:
            logger.info(f"Evaluating only metrics: {metrics}")

        # Run evaluation
        output = await run_evaluation(
            eval_config_path=eval_config_path,
            max_exercises=max_exercises,
            only_eval_metrics=list(metrics) if metrics else None,
        )

        # Save results
        save_evaluation_output(output, output.run_output_folder_path)
        logger.info("Evaluation completed successfully")

    except Exception:
        logger.error("Error during evaluation", exc_info=True)
        raise


if __name__ == "__main__":
    main()
