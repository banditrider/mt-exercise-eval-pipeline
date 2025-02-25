"""Task status enum definition."""

from enum import Enum


class TaskStatus(Enum):
    """Status of a task in the evaluation pipeline.

    Attributes:
        PENDING: Task has been created but not yet started
        RUNNING: Task is currently being executed
        COMPLETED: Task has finished successfully
        FAILED: Task has failed due to an error
    """

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"
