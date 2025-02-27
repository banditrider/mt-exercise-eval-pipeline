"""Utilities for writing evaluation results to files."""

import asyncio
import json
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import aiofiles  # type: ignore[import-untyped]
import yaml
from pydantic import BaseModel  # type: ignore

from src.config import config
from src.schemas.evaluation_schema import (
    FailedTaskEntry,
    MethodEvaluation,
    MethodMetadata,
    SkippedTaskEntry,
    SuccessfulTaskEntry,
    TaskError,
    TaskResult,
)
from src.schemas.metric_config_schema import MetricsConfig
from src.schemas.task_status import TaskStatus
from src.utils.logger import get_logger
from src.utils.paths import (
    get_method_dir,
    get_metric_dir,
    get_metric_file_path,
    get_output_dir,
    get_results_dir,
    get_run_dir,
)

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


class FileLockTimeout(Exception):
    """Raised when a file lock cannot be acquired within the timeout period."""

    pass


class OutputWriter:
    """Handles writing evaluation results to the filesystem.

    This class manages the creation of the output directory structure and
    writing of evaluation results in an asynchronous, thread-safe manner.
    """

    def __init__(
        self, lock_timeout: float = 30.0, max_retries: int = 3, is_continuation: bool = False
    ):
        """Initialize the output writer.

        Args:
            lock_timeout: Maximum time in seconds to wait for a file lock
            max_retries: Maximum number of times to retry a failed write
            is_continuation: Whether this is a continuation run
        """
        self.timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")  # Default timestamp
        self.file_prefix = ""
        self.run_dir: Optional[Path] = None
        self._file_locks: Dict[str, asyncio.Lock] = {}
        self.lock_timeout = lock_timeout
        self.max_retries = max_retries
        self.is_continuation = is_continuation

    async def initialize(self) -> None:
        """Initialize the output directory structure."""
        output_dir = get_output_dir()
        if not self.run_dir:  # Only set run_dir if it hasn't been set manually
            self.run_dir = output_dir / "results" / self.timestamp
        await ensure_directory(self.run_dir)
        logger.debug(f"Created output directory: {self.run_dir}")

    def _get_file_lock(self, filename: str) -> asyncio.Lock:
        """Get or create a lock for a specific file.

        Args:
            filename: Name of the file to get a lock for

        Returns:
            Lock for the specified file
        """
        if filename not in self._file_locks:
            self._file_locks[filename] = asyncio.Lock()
        return self._file_locks[filename]

    async def _acquire_lock(self, lock: asyncio.Lock, filename: str) -> bool:
        """Try to acquire a lock with timeout.

        Args:
            lock: The lock to acquire
            filename: Name of the file being locked (for logging)

        Returns:
            True if lock was acquired, False otherwise

        Raises:
            FileLockTimeout: If lock cannot be acquired within timeout
        """
        try:
            # Try to acquire the lock with timeout
            acquired = await asyncio.wait_for(lock.acquire(), timeout=self.lock_timeout)
            if acquired:
                logger.debug(f"Acquired lock for {filename}")
                return True
        except asyncio.TimeoutError:
            logger.error(f"Timeout waiting for lock on {filename}")
            raise FileLockTimeout(
                f"Could not acquire lock for {filename} within {self.lock_timeout} seconds"
            )
        return False

    def _serialize_data(self, data: Dict[str, Any]) -> str:
        """Serialize data to JSON string, handling datetime objects.

        Args:
            data: Data to serialize

        Returns:
            JSON string representation of the data
        """

        def datetime_handler(obj: Any) -> Any:
            if isinstance(obj, datetime):
                return obj.isoformat()
            if isinstance(obj, BaseModel):
                return obj.model_dump()
            if isinstance(obj, Enum):  # Handle Enum values
                return obj.value
            # Handle DotDict objects by converting them to regular dictionaries
            if obj.__class__.__name__ == "DotDict":
                return dict(obj)
            raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

        return json.dumps(data, default=datetime_handler, indent=2)

    async def append_jsonl(self, filepath: Path, data: Dict[str, Any]) -> None:
        """Append a JSON line to a file atomically.

        Args:
            filepath: Path to the JSONL file
            data: Data to append as a new line

        Raises:
            FileLockTimeout: If the file lock cannot be acquired
            IOError: If there's an error writing to the file
        """
        lock = self._get_file_lock(str(filepath))
        acquired = False

        try:
            # Try to acquire the lock
            acquired = await self._acquire_lock(lock, str(filepath))
            if not acquired:
                return

            # Ensure directory exists
            await ensure_directory(filepath.parent)

            # Prepare the JSON line
            json_line = self._serialize_data(data) + "\n"

            # Try multiple times to write the file
            for attempt in range(self.max_retries):
                try:
                    async with aiofiles.open(filepath, "a") as f:
                        await f.write(json_line)
                    logger.debug(f"Successfully wrote to {filepath} on attempt {attempt + 1}")
                    break
                except Exception as exc:
                    if attempt == self.max_retries - 1:  # Last attempt
                        logger.error(
                            f"Failed all {self.max_retries} attempts to write to {filepath}: {exc}"
                        )
                        raise
                    logger.warning(
                        f"Failed to write to {filepath} (attempt {attempt + 1}/{self.max_retries}): {exc}"
                    )
                    await asyncio.sleep(0.1 * (attempt + 1))  # Exponential backoff

        except FileLockTimeout as exc:
            logger.error(f"Lock timeout for {filepath}: {exc}")
            raise
        except Exception as exc:
            logger.error(f"Error writing to {filepath}: {exc}")
            raise
        finally:
            if acquired:
                lock.release()
                logger.debug(f"Released lock for {filepath}")

    async def append_failed_task(self, entry: FailedTaskEntry) -> None:
        """Append a failed task entry to failed_tasks.jsonl.

        Args:
            entry: The failed task entry to append
        """
        if not self.run_dir:
            raise RuntimeError("Output writer not initialized")

        filepath = self.run_dir / self.construct_filename("failed_tasks.jsonl")
        await self.append_jsonl(filepath, entry.model_dump())

    async def append_successful_task(self, entry: SuccessfulTaskEntry) -> None:
        """Append a successful task entry to successful_tasks.jsonl.

        Args:
            entry: The successful task entry to append
        """
        if not self.run_dir:
            raise RuntimeError("Output writer not initialized")

        filepath = self.run_dir / self.construct_filename("successful_tasks.jsonl")
        await self.append_jsonl(filepath, entry.model_dump())

    async def append_skipped_task(self, entry: SkippedTaskEntry) -> None:
        """Append a skipped task entry to skipped_tasks.jsonl.

        Args:
            entry: The skipped task entry to append
        """
        if not self.run_dir:
            raise RuntimeError("Output writer not initialized")

        filepath = self.run_dir / self.construct_filename("skipped_tasks.jsonl")
        await self.append_jsonl(filepath, entry.model_dump())

    async def write_run_config(self, config_dict: Dict[str, Any]) -> None:
        """Write the run configuration to a file.

        Args:
            config_dict: Configuration dictionary to write
        """
        if not self.run_dir:
            raise RuntimeError("Output writer not initialized")

        config_file = self.run_dir / self.construct_filename("config.json")
        await ensure_directory(self.run_dir)

        try:
            # Load and dump metrics config using the new schema
            metrics_file_name = config_dict["original_config"]["metrics_file_name"]
            config_dict["original_metrics"] = MetricsConfig.load_and_dump_config(metrics_file_name)

            # Add app config
            config_dict["application_config"] = (
                dict(config) if hasattr(config, "__dict__") else config
            )

            async with aiofiles.open(config_file, "w") as f:
                await f.write(self._serialize_data(config_dict))
            logger.debug(f"Wrote run configuration to {config_file}")

        except Exception as e:
            logger.error(f"Error writing run config: {e}")
            raise

    async def write_evaluation_result(
        self,
        metric_id: str,
        method: str,
        exercise_id: str,
        technique_id: str,
        result: TaskResult,
    ) -> None:
        """Write an evaluation result to the appropriate location.

        Args:
            metric_id: ID of the metric
            method: Name of the evaluation method
            exercise_id: ID of the exercise
            technique_id: Full technique identifier
            result: The task result to write

        Raises:
            RuntimeError: If output writer is not initialized
            FileLockTimeout: If the file lock cannot be acquired
            IOError: If there's an error writing to the file
        """
        if not self.run_dir:
            raise RuntimeError("Output writer not initialized")

        # Only write successful results to the metric-specific directories
        if result.status == TaskStatus.COMPLETED:
            # Create metric/method directory
            result_dir = self.run_dir / metric_id / method
            await ensure_directory(result_dir)

            # Create result filename
            result_file = result_dir / f"{exercise_id}_{technique_id.replace('/', '_')}.json"

            # Get lock for this file
            lock = self._get_file_lock(str(result_file))
            acquired = False

            try:
                # Try to acquire the lock
                acquired = await self._acquire_lock(lock, str(result_file))
                if not acquired:
                    return

                # Try multiple times to write the file
                for attempt in range(self.max_retries):
                    try:
                        async with aiofiles.open(result_file, "w") as f:
                            await f.write(self._serialize_data(result.model_dump()))
                        logger.debug(
                            f"Successfully wrote evaluation result to {result_file} on attempt {attempt + 1}"
                        )
                        break
                    except Exception as exc:
                        if attempt == self.max_retries - 1:  # Last attempt
                            logger.error(
                                f"Failed all {self.max_retries} attempts to write evaluation result to {result_file}: {exc}"
                            )
                            raise
                        logger.warning(
                            f"Failed to write evaluation result to {result_file} (attempt {attempt + 1}/{self.max_retries}): {exc}"
                        )
                        await asyncio.sleep(0.1 * (attempt + 1))  # Exponential backoff

            except FileLockTimeout as exc:
                logger.error(f"Lock timeout for evaluation result {result_file}: {exc}")
                raise
            except Exception as exc:
                logger.error(f"Error writing evaluation result to {result_file}: {exc}")
                raise
            finally:
                if acquired:
                    lock.release()
                    logger.debug(f"Released lock for {result_file}")

    def construct_filename(self, filename: str) -> str:
        """Construct a filename with the file prefix.

        Args:
            filename: The filename to construct
        """
        return f"{self.file_prefix}{filename}"

    async def write_evaluation_stats(self, stats_data: Dict[str, Any]) -> None:
        """Write evaluation stats to a file.

        Args:
            stats_data: Evaluation stats to write
        """
        if not self.run_dir:
            raise RuntimeError("Output writer not initialized")

        stats_file = self.run_dir / self.construct_filename("evaluation_stats.json")

        try:
            async with aiofiles.open(stats_file, "w") as f:
                await f.write(self._serialize_data(stats_data))
            logger.debug(f"Wrote evaluation stats to {stats_file}")
        except Exception as e:
            logger.error(f"Error writing evaluation stats: {e}")
            raise

    async def write_task_ids(self, task_ids: List[str]) -> None:
        """Write task IDs to a file.

        Args:
            task_ids: List of task IDs to write
        """
        if not self.run_dir:
            raise RuntimeError("Output writer not initialized")

        task_ids_file = self.run_dir / self.construct_filename("planned_tasks.txt")
        try:
            async with aiofiles.open(task_ids_file, "w") as f:
                await f.write("\n".join(task_ids))
            logger.debug(f"Wrote planned task IDs to {task_ids_file}")
        except Exception as e:
            logger.error(f"Error writing task IDs: {e}")
            raise
