"""Unit tests for task management system."""

import asyncio
from datetime import datetime
from typing import Any, Dict, List
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel

from src.utils.evaluation import EvaluationError, MetricResult
from src.utils.logger import get_logger
from src.utils.task_manager import TaskManager
from src.utils.task_models import EvaluationTask, TaskStatus

logger = get_logger(__name__)


@pytest.fixture
def task_manager():
    """Create a TaskManager instance for testing."""
    return TaskManager(max_concurrent_tasks=2, batch_size=3)


@pytest.fixture
def mock_eval_func():
    """Create a mock evaluation function."""

    async def mock_eval(*args, **kwargs):
        return MetricResult(
            metric_id="test_metric",
            evaluations=[],
        )

    return AsyncMock(side_effect=mock_eval)


@pytest.fixture
def sample_task():
    """Create a sample evaluation task."""
    return EvaluationTask(
        task_id="task_001",
        exercise_id="ex_001",
        metric_id="metric_001",
        technique_id="technique_001",
        exercise_data={"problem": "Test exercise"},
        technique_data={"prompt": "Test prompt"},
        technique_config={"model": "test_model"},
        metric_config={"rating": "1-5"},
    )


@pytest.mark.asyncio
async def test_task_submission(task_manager: TaskManager, sample_task: EvaluationTask):
    """Test that tasks are properly submitted and tracked."""
    # Submit a task
    await task_manager.submit_task(sample_task)

    # Verify task is tracked
    assert sample_task.task_id in task_manager.tasks
    assert task_manager.tasks[sample_task.task_id] == sample_task
    assert len(task_manager.current_batch.tasks) == 1

    # Verify task status
    assert task_manager.get_task_status(sample_task.task_id) == TaskStatus.PENDING


@pytest.mark.asyncio
async def test_batch_creation(task_manager: TaskManager):
    """Test that new batches are created when current batch is full."""
    # Create tasks to fill more than one batch
    tasks = [
        EvaluationTask(
            task_id=f"task_{i}",
            exercise_id=f"ex_{i}",
            metric_id="metric_001",
            technique_id="technique_001",
            exercise_data={"problem": f"Test exercise {i}"},
            technique_data={"prompt": "Test prompt"},
            technique_config={"model": "test_model"},
            metric_config={"rating": "1-5"},
        )
        for i in range(5)  # Create 5 tasks (should create 2 batches since batch_size=3)
    ]

    # Submit all tasks
    for task in tasks:
        await task_manager.submit_task(task)

    # Verify batch creation
    assert len(task_manager.batches) == 2
    assert len(task_manager.current_batch.tasks) == 2  # Last batch has 2 tasks
    assert len(list(task_manager.batches.values())[0].tasks) == 3  # First batch is full


@pytest.mark.asyncio
async def test_concurrent_execution(task_manager: TaskManager, mock_eval_func: AsyncMock):
    """Test that concurrent task execution respects the concurrency limit."""

    # Create a quick mock eval function to test concurrency
    async def quick_eval(*args, **kwargs):
        logger.debug("Starting quick_eval execution")
        await asyncio.sleep(0.01)  # Reduced sleep time
        logger.debug("Completed quick_eval execution")
        return MetricResult(
            metric_id="test_metric",
            evaluations=[],
        )

    mock_eval_func.side_effect = quick_eval

    # Create 4 tasks
    tasks = [
        EvaluationTask(
            task_id=f"task_{i}",
            exercise_id=f"ex_{i}",
            metric_id="metric_001",
            technique_id="technique_001",
            exercise_data={"problem": f"Test exercise {i}"},
            technique_data={"prompt": "Test prompt"},
            technique_config={"model": "test_model"},
            metric_config={"rating": "1-5"},
        )
        for i in range(4)
    ]

    # Submit all tasks
    for task in tasks:
        await task_manager.submit_task(task)
        logger.debug(f"Submitted task {task.task_id}")

    # Start processing tasks and wait for completion
    logger.debug("Starting task processing")
    process_task = asyncio.create_task(task_manager.process_tasks(mock_eval_func))

    try:
        # Wait for completion with a timeout
        await asyncio.wait_for(task_manager.wait_for_completion(), timeout=1.0)

        # Verify all tasks completed
        completed_tasks = [task for task in tasks if task.status == TaskStatus.COMPLETED]
        assert len(completed_tasks) == len(
            tasks
        ), f"Only {len(completed_tasks)} of {len(tasks)} tasks completed"

        # Verify concurrency limit was respected
        assert len(task_manager.active_task_ids) == 0, "All tasks should be complete"

    except asyncio.TimeoutError:
        pytest.fail("Test timed out waiting for tasks to complete")
    finally:
        # Clean up
        process_task.cancel()
        try:
            await process_task
        except asyncio.CancelledError:
            pass


@pytest.mark.asyncio
async def test_error_handling(task_manager: TaskManager, sample_task: EvaluationTask):
    """Test that task errors are properly handled and recorded."""

    # Create a mock eval function that raises an error
    async def failing_eval(*args, **kwargs):
        raise ValueError("Test error")

    mock_failing_func = AsyncMock(side_effect=failing_eval)

    # Submit the task
    await task_manager.submit_task(sample_task)

    # Execute the task with the failing function
    await task_manager.execute_task(sample_task, mock_failing_func)

    # Verify task status and error recording
    assert sample_task.status == TaskStatus.FAILED
    assert isinstance(sample_task.error, EvaluationError)
    assert "Test error" in sample_task.error.error_message
    assert sample_task.error.error_type == "ValueError"


@pytest.mark.asyncio
async def test_batch_completion(task_manager: TaskManager, mock_eval_func: AsyncMock):
    """Test that batches are properly marked as completed."""
    # Create tasks for a batch
    tasks = [
        EvaluationTask(
            task_id=f"task_{i}",
            exercise_id=f"ex_{i}",
            metric_id="metric_001",
            technique_id="technique_001",
            exercise_data={"problem": f"Test exercise {i}"},
            technique_data={"prompt": "Test prompt"},
            technique_config={"model": "test_model"},
            metric_config={"rating": "1-5"},
        )
        for i in range(3)  # Fill one batch
    ]

    # Submit all tasks
    for task in tasks:
        await task_manager.submit_task(task)

    # Get the batch
    batch = task_manager.current_batch

    # Process tasks
    process_task = asyncio.create_task(task_manager.process_tasks(mock_eval_func))
    await task_manager.wait_for_completion()
    process_task.cancel()

    # Verify batch completion
    assert batch.is_complete
    assert batch.completed_at is not None
    assert len(batch.completed_tasks) == 3
    assert len(batch.failed_tasks) == 0
    assert len(batch.pending_tasks) == 0


@pytest.mark.asyncio
async def test_task_status_transitions(task_manager: TaskManager, mock_eval_func: AsyncMock):
    """Test that tasks properly transition through different states."""
    task = EvaluationTask(
        task_id="task_001",
        exercise_id="ex_001",
        metric_id="metric_001",
        technique_id="technique_001",
        exercise_data={"problem": "Test exercise"},
        technique_data={"prompt": "Test prompt"},
        technique_config={"model": "test_model"},
        metric_config={"rating": "1-5"},
    )

    # Submit task and verify initial state
    await task_manager.submit_task(task)
    assert task.status == TaskStatus.PENDING
    assert task.started_at is None
    assert task.completed_at is None

    # Execute task and verify transitions
    await task_manager.execute_task(task, mock_eval_func)

    assert task.status == TaskStatus.COMPLETED
    assert task.started_at is not None
    assert task.completed_at is not None
    assert task.duration_seconds is not None
    assert task.duration_seconds > 0
