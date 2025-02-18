"""Task manager for handling async evaluation tasks."""

import asyncio
import logging
import sys
import traceback
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

from pydantic import BaseModel

from src.schemas.evaluation_schema import (
    MethodError,
    MethodEvaluation,
    MethodMetadata,
    MetricResult,
)
from src.utils.task_models import EvaluationTask, TaskBatch, TaskStatus

logger = logging.getLogger(__name__)


class TaskResult(BaseModel):
    """Model for task evaluation results."""

    task_id: str
    technique_meta: MethodMetadata
    evaluations: List[MethodEvaluation]
    error: Optional[MethodError] = None
    status: TaskStatus = TaskStatus.PENDING


class TaskManager:
    """Manager for handling evaluation tasks.

    This class manages the execution of evaluation tasks, including:
    - Submitting tasks for evaluation
    - Processing tasks in batches
    - Tracking task status and results
    - Managing concurrency limits
    """

    def __init__(self, max_concurrent_tasks: int = 20, batch_size: int = 100):
        """Initialize the task manager.

        Args:
            max_concurrent_tasks: Maximum number of tasks to process concurrently
            batch_size: Size of task batches
        """
        self.max_concurrent_tasks = max_concurrent_tasks
        self.batch_size = batch_size
        self.tasks: Dict[str, EvaluationTask] = {}
        self.batches: Dict[str, TaskBatch] = {}
        self.current_batch: Optional[TaskBatch] = None
        self.processing = False
        self.task_semaphore = asyncio.Semaphore(max_concurrent_tasks)
        self.completed_task_ids: Set[str] = set()
        self.active_task_ids: Set[str] = set()

    async def submit_task(self, task: EvaluationTask) -> None:
        """Submit a task for evaluation.

        Args:
            task: Task to submit
        """
        self.tasks[task.task_id] = task

        # Create new batch if needed
        if not self.current_batch or len(self.current_batch.tasks) >= self.batch_size:
            batch_id = str(uuid.uuid4())
            self.current_batch = TaskBatch(batch_id=batch_id)
            self.batches[batch_id] = self.current_batch

        self.current_batch.tasks.append(task)
        logger.debug(f"Submitted task {task.task_id}")

    def get_all_results(self) -> List[EvaluationTask]:
        """Get all completed tasks.

        Returns:
            List of completed tasks
        """
        return [task for task in self.tasks.values() if task.status != TaskStatus.PENDING]

    async def wait_for_completion(self) -> None:
        """Wait for all submitted tasks to complete."""
        while any(task.status == TaskStatus.PENDING for task in self.tasks.values()):
            await asyncio.sleep(0.1)

    async def process_task(self, task: EvaluationTask, method: Any) -> None:
        """Process a single task.

        Args:
            task: Task to process
            method: Evaluation method to use
        """
        try:
            # Run evaluation
            all_results = await method.evaluate(task.technique_meta)

            # Create evaluations for each model result
            evaluations = []
            for score, metadata in all_results:
                evaluations.append(
                    MethodEvaluation(
                        method=task.technique_meta.technique_id.split("/")[
                            0
                        ],  # Method name is first component
                        technique_meta=task.technique_meta,
                        score=score,
                        technique_metadata=metadata,
                    )
                )

            # Update task result
            task.result = TaskResult(
                task_id=task.task_id,
                technique_meta=task.technique_meta,
                evaluations=evaluations,
                status=TaskStatus.COMPLETED,
            )
            task.status = TaskStatus.COMPLETED
            logger.info(
                f"Task {task.task_id} completed successfully with {len(evaluations)} evaluations"
            )

            # Update batch completion if all tasks in batch are done
            batch = next((b for b in self.batches.values() if task in b.tasks), None)
            if batch and all(t.status != TaskStatus.PENDING for t in batch.tasks):
                batch.completed_at = datetime.now()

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

    async def process_tasks(self, get_method_func: Any) -> None:
        """Process all submitted tasks.

        Args:
            get_method_func: Function to get evaluation method instances
        """
        self.processing = True
        try:
            while True:
                # Get pending tasks
                pending_tasks = [
                    task
                    for task in self.tasks.values()
                    if task.status == TaskStatus.PENDING
                    and task.task_id not in self.completed_task_ids
                ]

                if not pending_tasks:
                    await asyncio.sleep(0.1)
                    continue

                # Process tasks with concurrency limit
                async with self.task_semaphore:
                    for task in pending_tasks:
                        if task.task_id in self.completed_task_ids:
                            continue

                        # Extract method name from technique_id
                        method_name = task.technique_meta.technique_id.split("/")[0]
                        method = get_method_func(method_name)
                        await self.process_task(task, method)
                        self.completed_task_ids.add(task.task_id)

        except asyncio.CancelledError:
            logger.info("Task processing cancelled")
            self.processing = False
            raise

    def get_task_status(self, task_id: str) -> Optional[TaskStatus]:
        """Get the status of a specific task.

        Args:
            task_id: ID of the task to check

        Returns:
            The task's status if found, None otherwise
        """
        task = self.tasks.get(task_id)
        return task.status if task else None

    def get_batch_status(self, batch_id: str) -> Optional[TaskBatch]:
        """Get the status of a specific batch.

        Args:
            batch_id: ID of the batch to check

        Returns:
            The batch if found, None otherwise
        """
        batch = self.batches.get(batch_id)
        return batch if batch else None

    async def execute_task(self, task: EvaluationTask, get_method_func: Any) -> None:
        """Execute a single task.

        Args:
            task: Task to execute
            get_method_func: Function to get evaluation method
        """
        task.started_at = datetime.now()
        self.active_task_ids.add(task.task_id)

        try:
            # Extract method name from technique_id
            method_name = task.technique_meta.technique_id.split("/")[0]
            method = get_method_func(method_name)
            await self.process_task(task, method)

            task.completed_at = datetime.now()
            task.duration_seconds = (task.completed_at - task.started_at).total_seconds()

        finally:
            self.active_task_ids.remove(task.task_id)
            self.completed_task_ids.add(task.task_id)
