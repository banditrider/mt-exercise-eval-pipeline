"""Utilities for writing evaluation results to files."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union

import aiofiles  # type: ignore[import-untyped]
from pydantic import BaseModel

from src.schemas.evaluation_schema import MethodEvaluation, MethodMetadata
from src.utils.logger import get_logger
from src.utils.paths import get_method_dir, get_metric_dir, get_results_dir, get_run_dir

logger = get_logger(__name__)


def get_current_run_timestamp() -> str:
    """Get a formatted timestamp string for the current run.

    Returns:
        Timestamp string in format YYYY-MM-DD_HH-MM-SS
    """
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


async def ensure_directory(path: Path) -> None:
    """Ensure a directory exists, creating it if necessary.

    Args:
        path: Path to the directory to ensure exists
    """
    path.mkdir(parents=True, exist_ok=True)


class OutputWriter:
    """Handles writing evaluation results to the filesystem.

    This class manages the creation of the output directory structure and
    writing of evaluation results in an asynchronous, thread-safe manner.
    """

    def __init__(self, timestamp: Optional[str] = None):
        """Initialize the output writer.

        Args:
            timestamp: Optional timestamp string for the run directory.
                      If not provided, generates a new timestamp.
        """
        self.timestamp = timestamp or get_current_run_timestamp()
        self.run_dir = get_run_dir(self.timestamp)

    async def initialize(self) -> None:
        """Initialize the output directory structure."""
        await ensure_directory(self.run_dir)
        logger.info(f"Initialized output directory at: {self.run_dir}")

    async def write_run_config(self, config: Dict[str, Any]) -> None:
        """Write the run configuration to a JSON file.

        Args:
            config: Dictionary containing the run configuration
        """
        config_path = self.run_dir / "config.json"
        try:
            async with aiofiles.open(config_path, "w") as f:
                await f.write(json.dumps(config, indent=2))
            logger.debug(f"Wrote run configuration to: {config_path}")
        except Exception as e:
            logger.error(f"Failed to write run configuration: {str(e)}")
            raise

    async def write_evaluation_result(
        self,
        metric_id: str,
        method: str,
        exercise_id: str,
        technique_id: str,
        result: Union[Dict[str, Any], BaseModel],
    ) -> None:
        """Write an evaluation result to the appropriate location.

        Args:
            metric_id: ID of the metric (e.g., 'task-is-clear')
            method: Name of the evaluation method (e.g., 'llm-as-a-judge')
            exercise_id: ID of the exercise being evaluated
            technique_id: Full technique identifier
            result: Evaluation result to write (dict or Pydantic model)
        """
        # Create metric and method directories
        metric_dir = get_metric_dir(self.run_dir, metric_id)
        method_dir = get_method_dir(metric_dir, method)
        await ensure_directory(method_dir)

        # Create filename from exercise ID and technique ID
        safe_technique_id = technique_id.replace("/", "_")
        filename = f"{exercise_id}_{safe_technique_id}.json"
        file_path = method_dir / filename

        try:
            # Convert result to JSON-serializable dict if it's a Pydantic model
            if isinstance(result, BaseModel):
                result_dict = result.model_dump()
            else:
                result_dict = result

            async with aiofiles.open(file_path, "w") as f:
                await f.write(json.dumps(result_dict, indent=2))
            logger.debug(f"Wrote evaluation result to: {file_path}")

        except Exception as e:
            logger.error(
                f"Failed to write evaluation result for {exercise_id} ({technique_id}): {str(e)}"
            )
            # Don't raise the exception - we don't want to fail the evaluation for output errors
            # But we've logged it for debugging
