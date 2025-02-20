"""CLI commands for batch operations."""

import asyncio
import json
from pathlib import Path
from typing import List, Optional

import click
import yaml

from src.batch.batch_manager import BatchManager
from src.batch.logger import batch_logger
from src.utils.exercise_formatting import load_dataset


@click.group()
def batch():
    """Commands for managing batch operations."""
    pass


@batch.command()
@click.argument("eval_config", type=click.Path(exists=True))
@click.option("--max-exercises", type=int, help="Maximum number of exercises to evaluate")
@click.option(
    "--only-metrics",
    type=str,
    multiple=True,
    help="Only evaluate specific metrics (can be specified multiple times)",
)
async def create(
    eval_config: str, max_exercises: Optional[int] = None, only_metrics: Optional[List[str]] = None
) -> None:
    """Create batch jobs from an evaluation config file."""
    try:
        # Load evaluation config
        with open(eval_config, "r") as f:
            config = yaml.safe_load(f)

        # Get metrics file name from config
        metrics_file_name = config.get("metrics_file_name")
        if not metrics_file_name:
            raise click.ClickException("metrics_file_name not found in evaluation config")

        # Load dataset
        dataset = load_dataset()
        if max_exercises and max_exercises > 0:
            dataset = dataset[:max_exercises]

        # Initialize batch manager
        manager = BatchManager()

        # Process each metric
        for metric_id, metric_config in config["metric_methods"].items():
            # Skip if not in only_metrics (if specified)
            if only_metrics and metric_id not in only_metrics:
                continue

            # Get llm-as-a-judge techniques
            techniques = [
                t for t in metric_config["eval_techniques"] if t.startswith("llm-as-a-judge/")
            ]

            if not techniques:
                batch_logger.info(f"No llm-as-a-judge techniques for metric {metric_id}, skipping")
                continue

            # Create batch
            try:
                metadata = await manager.create_batch(
                    metric_id=metric_id,
                    exercises=dataset,
                    techniques=techniques,
                    metrics_file_name=metrics_file_name,
                )
                click.echo(f"Created batch {metadata.batch_id} for metric {metric_id}")
            except Exception as e:
                batch_logger.error(f"Failed to create batch for metric {metric_id}: {str(e)}")
                continue

    except Exception as e:
        batch_logger.error(f"Failed to create batches: {str(e)}")
        raise click.ClickException(str(e))


@batch.command()
@click.argument("batch_id", required=False)
@click.option("--metric", help="Filter by metric ID")
@click.option("--status", help="Filter by status")
async def status(
    batch_id: Optional[str] = None, metric: Optional[str] = None, status: Optional[str] = None
) -> None:
    """Check status of batch jobs."""
    try:
        manager = BatchManager()

        if batch_id:
            # Check specific batch
            metadata = await manager.check_status(batch_id)
            if metadata:
                click.echo(json.dumps(metadata.model_dump(), indent=2))
            else:
                click.echo(f"Batch {batch_id} not found")
        else:
            # List batches with optional filters
            batches = await manager.list_batches(status=status, metric_id=metric)
            for batch in batches:
                click.echo(json.dumps(batch.model_dump(), indent=2))
                click.echo("---")

    except Exception as e:
        batch_logger.error(f"Failed to check status: {str(e)}")
        raise click.ClickException(str(e))


@batch.command()
@click.argument("batch_id")
async def results(batch_id: str) -> None:
    """Fetch results for a completed batch."""
    try:
        manager = BatchManager()

        # Fetch results
        output_path = await manager.fetch_results(batch_id)
        if output_path:
            click.echo(f"Results saved to {output_path}")
        else:
            click.echo(f"Failed to fetch results for batch {batch_id}")

    except Exception as e:
        batch_logger.error(f"Failed to fetch results: {str(e)}")
        raise click.ClickException(str(e))


@batch.command()
@click.option("--metric", help="Filter by metric ID")
@click.option("--status", help="Filter by status")
async def list_batches(metric: Optional[str] = None, status: Optional[str] = None) -> None:
    """List all batch jobs."""
    try:
        manager = BatchManager()
        batches = await manager.list_batches(status=status, metric_id=metric)

        for batch in batches:
            click.echo(json.dumps(batch.model_dump(), indent=2))
            click.echo("---")

    except Exception as e:
        batch_logger.error(f"Failed to list batches: {str(e)}")
        raise click.ClickException(str(e))


def main() -> None:
    """Entry point for the batch CLI."""
    asyncio.run(batch())
