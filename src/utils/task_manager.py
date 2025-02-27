"""Task manager for handling async evaluation tasks."""

import asyncio
import json
import logging
import sys
import traceback
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

from pydantic import ValidationError  # type: ignore

from src.config import config
from src.schemas.dataset_schema import MissingAttributeError
from src.schemas.evaluation_schema import (
    FailedTaskEntry,
    MethodError,
    MethodEvaluation,
    MethodMetadata,
    MetricResult,
    SkippedTaskEntry,
    SuccessfulTaskEntry,
    TaskError,
    TaskResult,
)
from src.utils.output_writer import OutputWriter
from src.utils.task_models import EvaluationTask, TaskStatus

logger = logging.getLogger(__name__)


class DuplicateTaskError(Exception):
    """Raised when attempting to submit a task with an ID that already exists."""

    pass


class TaskManager:
    """Manager for handling evaluation tasks.

    This class manages the execution of evaluation tasks, including:
    - Submitting tasks for evaluation
    - Processing tasks concurrently with semaphore-based limits
    - Tracking task status and results
    - Writing results to the filesystem
    """

    def __init__(self, output_writer: Optional[OutputWriter] = None):
        """Initialize the task manager.

        Args:
            output_writer: Optional OutputWriter instance for writing results.
                         If not provided, results won't be written to files.
        """
        self.tasks: Dict[str, EvaluationTask] = {}
        self.processing = False
        max_simultaneous = getattr(config.evaluation.run, "max_simultaneous_evaluations", 20)
        logger.info(f"Setting max simultaneous evaluations to {max_simultaneous}")
        self.task_semaphore = asyncio.Semaphore(max_simultaneous)
        self.completed_task_ids: Set[str] = set()
        self.active_task_ids: Set[str] = set()
        self.output_writer = output_writer

    async def submit_task(self, task: EvaluationTask) -> None:
        """Submit a task for evaluation.

        Args:
            task: Task to submit

        Raises:
            DuplicateTaskError: If a task with the same ID already exists
        """
        if task.task_id in self.tasks:
            error_msg = f"Task with ID {task.task_id} already exists"
            logger.error(error_msg)
            raise DuplicateTaskError(error_msg)

        self.tasks[task.task_id] = task
        logger.debug(f"Submitted task {task.task_id}")

    def get_all_results(self) -> List[EvaluationTask]:
        """Get all completed tasks.

        Returns:
            List of completed tasks
        """
        return [task for task in self.tasks.values() if task.status != TaskStatus.PENDING]

    async def wait_for_completion(self) -> None:
        """Wait for all submitted tasks to complete."""
        if not self.processing:
            return
        while any(task.status == TaskStatus.PENDING for task in self.tasks.values()):
            await asyncio.sleep(0.1)

    async def process_task(self, task: EvaluationTask, method: Any) -> None:
        """Process a single task.

        Args:
            task: Task to process
            method: Evaluation method to use
        """
        task.started_at = datetime.now()  # Set start time
        try:
            # Run evaluation
            all_results = await method.evaluate(task.technique_meta)

            # Create evaluations for each model result
            evaluations = []
            for score, metadata in all_results:
                try:
                    evaluation = MethodEvaluation(
                        exercise_id=task.technique_meta.exercise_id,
                        metric_id=task.technique_meta.metric_id,
                        technique_id=task.technique_meta.technique_id,
                        metrics_file_name=task.technique_meta.metrics_file_name,
                        method=task.technique_meta.technique_id.split("/")[0],
                        score=score,
                        evaluation_details=metadata,
                    )
                except ValidationError as e:
                    logger.error("Validation failed for MethodEvaluation with data:")
                    logger.error(f"  exercise_id: {task.technique_meta.exercise_id}")
                    logger.error(f"  metric_id: {task.technique_meta.metric_id}")
                    logger.error(f"  technique_id: {task.technique_meta.technique_id}")
                    logger.error(f"  score: {score}")
                    try:
                        logger.error(
                            f"  evaluation_details (might be incomplete): {json.dumps(metadata, indent=2, skipkeys=True, default=str)}"
                        )
                    except Exception:
                        # Fallback to string representation
                        logger.error(f"  evaluation_details: {str(metadata)}")

                    # Format validation errors nicely
                    logger.error("Validation errors:")
                    for error in e.errors():
                        location = " -> ".join(str(loc) for loc in error["loc"])
                        logger.error(f"  {location}:")
                        logger.error(f"    type: {error['type']}")
                        logger.error(f"    msg:  {error['msg']}")
                        if "ctx" in error:
                            logger.error(
                                f"    ctx:  {json.dumps(error['ctx'], indent=6, skipkeys=True, default=str)}"
                            )
                    raise
                evaluations.append(evaluation)

            # Update task result
            task.result = TaskResult(
                task_id=task.task_id,
                technique_meta=task.technique_meta,
                evaluations=evaluations,
                status=TaskStatus.COMPLETED,
            )
            task.status = TaskStatus.COMPLETED
            task.completed_at = datetime.now()  # Set completion time
            task.duration_seconds = (task.completed_at - task.started_at).total_seconds()

            logger.info(
                f"Task {task.task_id} completed successfully with {len(evaluations)} evaluations in {task.duration_seconds:.2f}s"
            )

            # Write result to file if output writer is configured
            if self.output_writer and task.result:
                method_name = task.technique_meta.technique_id.split("/")[0]
                # Write the evaluation result
                await self.output_writer.write_evaluation_result(
                    metric_id=task.technique_meta.metric_id,
                    method=method_name,
                    exercise_id=task.technique_meta.exercise_id,
                    technique_id=task.technique_meta.technique_id,
                    result=task.result,
                )

                # Track successful task
                await self.output_writer.append_successful_task(
                    SuccessfulTaskEntry(
                        task_id=task.task_id,
                        timestamp=datetime.now(),
                        method_metadata=task.technique_meta,
                        duration_seconds=task.duration_seconds,
                    )
                )

        except MissingAttributeError as e:
            # Handle missing attribute by marking task as skipped
            logger.debug(f"Task {task.task_id} skipped: {str(e)}")

            task.result = TaskResult(
                task_id=task.task_id,
                technique_meta=task.technique_meta,
                evaluations=[],
                status=TaskStatus.SKIPPED,
            )
            task.status = TaskStatus.SKIPPED
            task.completed_at = datetime.now()
            task.duration_seconds = (task.completed_at - task.started_at).total_seconds()

            # Track skipped task if output writer is configured
            if self.output_writer:
                await self.output_writer.append_skipped_task(
                    SkippedTaskEntry(
                        task_id=task.task_id,
                        timestamp=datetime.now(),
                        method_metadata=task.technique_meta,
                        message=str(e),
                    )
                )

        except Exception as e:
            error_msg = str(e)
            logger.error(f"Task {task.task_id} failed: {error_msg}")

            # Get traceback if available
            tb_str = None
            if sys.exc_info()[2] is not None:
                tb_str = "".join(traceback.format_exception(*sys.exc_info()))

            error_message = error_msg if tb_str is None else f"{error_msg}\n\nTraceback:\n{tb_str}"
            error_type = type(e).__name__
            error_details = {
                "metric_id": task.technique_meta.metric_id,
                "technique_id": task.technique_meta.technique_id,
                "traceback": tb_str,
            }

            error = MethodError(
                exercise_id=task.technique_meta.exercise_id,
                method_id=task.technique_meta.technique_id,
                error_message=error_message,
                error_type=error_type,
                error_details=error_details,
                method_meta=task.technique_meta,
            )

            task.result = TaskResult(
                task_id=task.task_id,
                technique_meta=task.technique_meta,
                evaluations=[],
                error=error,
                status=TaskStatus.FAILED,
            )
            task.status = TaskStatus.FAILED
            task.error = error

            # Track failed task if output writer is configured
            if self.output_writer:
                await self.output_writer.append_failed_task(
                    FailedTaskEntry(
                        task_id=task.task_id,
                        timestamp=datetime.now(),
                        method_metadata=task.technique_meta,
                        error=TaskError(
                            message=error_message,
                            type=error_type,
                            traceback=tb_str,
                            details=error_details,
                        ),
                    )
                )

    async def execute_task(self, task: EvaluationTask, get_method_func: Any) -> None:
        """Execute a single task with semaphore control.

        Args:
            task: Task to execute
            get_method_func: Function to get evaluation method
        """
        task.started_at = datetime.now()
        self.active_task_ids.add(task.task_id)

        try:
            async with self.task_semaphore:
                # Extract method name from technique_id
                method_name = task.technique_meta.technique_id.split("/")[0]
                method = get_method_func(method_name)
                await self.process_task(task, method)

                task.completed_at = datetime.now()
                task.duration_seconds = (task.completed_at - task.started_at).total_seconds()

        finally:
            self.active_task_ids.remove(task.task_id)
            self.completed_task_ids.add(task.task_id)

    async def process_tasks(self, get_method_func: Any) -> None:
        """Process all submitted tasks concurrently.

        Args:
            get_method_func: Function to get evaluation method instances
        """
        self.processing = True
        try:
            # Create tasks for all pending evaluations
            tasks = [
                asyncio.create_task(self.execute_task(task, get_method_func))
                for task in self.tasks.values()
                if task.status == TaskStatus.PENDING
            ]

            # Wait for all tasks to complete
            await asyncio.gather(*tasks, return_exceptions=True)

        except asyncio.CancelledError:
            logger.info("Task processing cancelled")
            self.processing = False
            raise
        finally:
            self.processing = False

    def get_task_status(self, task_id: str) -> Optional[TaskStatus]:
        """Get the status of a specific task.

        Args:
            task_id: ID of the task to check

        Returns:
            The task's status if found, None otherwise
        """
        task = self.tasks.get(task_id)
        return task.status if task else None
