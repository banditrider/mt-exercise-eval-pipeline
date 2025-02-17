"""Task manager for handling async evaluation tasks."""

import asyncio
import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

from src.utils.shared_models import MethodEvaluation, MetricResult
from src.utils.task_models import EvaluationTask, TaskBatch, TaskStatus

logger = logging.getLogger(__name__)


class TaskManager:
    """Manages async evaluation tasks with batching and concurrency control."""

    def __init__(
        self,
        max_concurrent_tasks: int = 20,
        batch_size: int = 100,
    ):
        """Initialize the task manager.

        Args:
            max_concurrent_tasks: Maximum number of tasks that can run concurrently
            batch_size: Maximum number of tasks in a batch
        """
        self.max_concurrent_tasks = max_concurrent_tasks
        self.batch_size = batch_size

        # Task tracking
        self.tasks: Dict[str, EvaluationTask] = {}
        self.batches: Dict[str, TaskBatch] = {}
        self.active_task_ids: Set[str] = set()

        # Async primitives
        self.semaphore = asyncio.Semaphore(max_concurrent_tasks)
        self.task_queue: asyncio.Queue[EvaluationTask] = asyncio.Queue()
        self.completion_event = asyncio.Event()
        self._running_tasks: Set[asyncio.Task] = set()
        self._total_tasks = 0
        self._completed_tasks = 0

        # Batch tracking
        self.current_batch: Optional[TaskBatch] = None
        self._create_new_batch()

    def _create_new_batch(self) -> None:
        """Create a new batch for tasks."""
        batch_id = f"batch_{uuid.uuid4().hex[:8]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.current_batch = TaskBatch(batch_id=batch_id)
        self.batches[batch_id] = self.current_batch

    async def submit_task(self, task: EvaluationTask) -> None:
        """Submit a task for execution.

        Args:
            task: The evaluation task to submit
        """
        if task.task_id in self.tasks:
            logger.warning(f"Task {task.task_id} already exists, skipping")
            return

        self.tasks[task.task_id] = task
        self._total_tasks += 1

        # Add to current batch
        if self.current_batch and len(self.current_batch.tasks) < self.batch_size:
            self.current_batch.tasks.append(task)
        else:
            # Current batch is full, create new one
            if self.current_batch:
                logger.info(f"Batch {self.current_batch.batch_id} is full, creating new batch")
            self._create_new_batch()
            self.current_batch.tasks.append(task)

        # Add to queue for execution
        await self.task_queue.put(task)

    async def execute_task(self, task: EvaluationTask, get_method_func: Any) -> None:
        """Execute a single task with the provided evaluation function.

        Args:
            task: The task to execute
            get_method_func: Function to get the evaluation method instance
        """
        async with self.semaphore:
            self.active_task_ids.add(task.task_id)
            task.start()

            try:
                # Get the method instance
                method = get_method_func(task.technique_config["method"])
                # Call evaluate on the method instance
                score, metadata = await method.evaluate(
                    technique_config=task.technique_config,
                    exercise_data=task.exercise_data,
                    technique_data=task.technique_data,
                    metric_config=task.metric_config,
                )
                # Create the method evaluation
                method_eval = MethodEvaluation(
                    method=task.technique_config["method"],
                    technique_id=task.technique_id,
                    score=score,
                    technique_metadata=metadata,
                )
                # Create the metric result
                result = MetricResult(
                    metric_id=task.metric_id,
                    evaluations=[method_eval],
                )
                task.complete(result)
                logger.info(f"Task {task.task_id} completed successfully")

            except Exception as e:
                logger.error(f"Task {task.task_id} failed: {str(e)}", exc_info=True)
                task.fail(e)

            finally:
                self.active_task_ids.remove(task.task_id)
                self._completed_tasks += 1

                # Check if this was the last task
                if self._completed_tasks == self._total_tasks:
                    logger.debug(
                        f"All tasks completed ({self._completed_tasks}/{self._total_tasks})"
                    )
                    self.completion_event.set()

    async def process_tasks(self, eval_func: Any) -> None:
        """Process tasks from the queue until completion.

        Args:
            eval_func: Async function that performs the evaluation
        """
        try:
            while True:
                try:
                    task = await self.task_queue.get()
                    # Create and track the task
                    task_obj = asyncio.create_task(self.execute_task(task, eval_func))
                    self._running_tasks.add(task_obj)

                    # Set up callback to remove task and mark queue task as done
                    def cleanup_task(t):
                        self._running_tasks.discard(t)
                        self.task_queue.task_done()

                    task_obj.add_done_callback(cleanup_task)

                except asyncio.CancelledError:
                    break

                except Exception as e:
                    logger.error(f"Error processing task queue: {str(e)}", exc_info=True)
                    break
        finally:
            # Wait for any remaining tasks to complete
            if self._running_tasks:
                await asyncio.gather(*self._running_tasks, return_exceptions=True)

    async def wait_for_completion(self) -> None:
        """Wait for all tasks to complete."""
        # First wait for the completion event
        await self.completion_event.wait()

        # Then wait for any remaining running tasks
        if self._running_tasks:
            await asyncio.gather(*self._running_tasks, return_exceptions=True)

        # Complete any remaining batches
        for batch in self.batches.values():
            if not batch.completed_at:
                batch.complete_batch()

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
        return self.batches.get(batch_id)

    def get_all_results(self) -> List[EvaluationTask]:
        """Get all completed tasks.

        Returns:
            List of all tasks that have been processed
        """
        return list(self.tasks.values())
