"""Tests for annotation schema conversion functionality."""

import json
import logging
from datetime import datetime
from pathlib import Path

import pytest
from dateutil.parser import parse as parse_datetime

from src.schemas.automated_annotations_schema import (
    Annotations,
    ExerciseAnnotation,
    TechniqueAnnotation,
)
from src.schemas.metrics_schema import BloomLevel, BooleanMetricValue
from src.utils.logger import get_logger

logger = get_logger(__name__)


@pytest.fixture(autouse=True)
def setup_logging():
    """Configure logging for all tests in this module."""
    logging.basicConfig(level=logging.DEBUG)


@pytest.fixture
def sample_expert_annotations(tmp_path: Path) -> Path:
    """Create a sample expert annotations file.

    Args:
        tmp_path: Pytest fixture providing temporary directory path

    Returns:
        Path to the created annotations file
    """
    annotations = {
        "annotations": {
            "exercise-123": {
                "metrics": {
                    "task_is_clear": True,
                    "task_is_solvable": False,
                    "bloom_level_of_exercise": "2",
                    "expected_bloom_level": "3",
                    "exercise_difficulty_level": "nA",
                },
                "quickNotes": "Test note",
                "isCompleted": True,
                "last_updated": "2024-02-20T14:30:00Z",
            }
        }
    }

    file_path = tmp_path / "test_annotations.json"
    with open(file_path, "w") as f:
        json.dump(annotations, f)

    logger.debug(f"Created sample annotations file at {file_path}")
    logger.debug(f"Sample annotations content: {json.dumps(annotations, indent=2)}")

    return file_path


def test_expert_annotation_conversion(sample_expert_annotations: Path):
    """Test conversion of expert annotations to new format.

    Args:
        sample_expert_annotations: Path to sample annotations file
    """
    logger.info("Testing expert annotation conversion")

    # Load annotations using the conversion method
    annotations = Annotations.from_expert_annotations(
        str(sample_expert_annotations), expert_id="expert/test"
    )

    # Get the test exercise annotation
    exercise = annotations.annotations["exercise-123"]
    logger.debug(f"Converted exercise annotation: {exercise.model_dump_json(indent=2)}")

    # Test basic properties
    assert exercise.quickNotes == "Test note"
    assert exercise.isCompleted is True

    # Test last_updated datetime
    expected_dt = parse_datetime("2024-02-20T14:30:00Z")
    assert exercise.last_updated == expected_dt

    # Test boolean metric conversion
    task_is_clear = exercise.metrics["task_is_clear"]["expert/test"]
    assert isinstance(task_is_clear.score, BooleanMetricValue)
    assert task_is_clear.score.value is True

    task_is_solvable = exercise.metrics["task_is_solvable"]["expert/test"]
    assert isinstance(task_is_solvable.score, BooleanMetricValue)
    assert task_is_solvable.score.value is False

    # Test enum metric conversion
    bloom_level = exercise.metrics["bloom_level_of_exercise"]["expert/test"]
    assert bloom_level.score == BloomLevel.UNDERSTAND  # "2" maps to UNDERSTAND

    expected_bloom = exercise.metrics["expected_bloom_level"]["expert/test"]
    assert expected_bloom.score == BloomLevel.APPLY  # "3" maps to APPLY

    # Test not applicable value
    difficulty = exercise.metrics["exercise_difficulty_level"]["expert/test"]
    assert difficulty.score == "nA"

    # Test metric structure
    for metric_id, techniques in exercise.metrics.items():
        logger.debug(
            f"Checking metric {metric_id}: {json.dumps(techniques['expert/test'].model_dump(), indent=2)}"
        )
        assert "expert/test" in techniques
        technique = techniques["expert/test"]
        assert isinstance(technique, TechniqueAnnotation)
        assert hasattr(technique, "score")
        assert technique.confidence is None
        assert technique.explanation is None


def test_expert_annotation_update(sample_expert_annotations: Path):
    """Test updating existing annotations with expert annotations.

    Args:
        sample_expert_annotations: Path to sample annotations file
    """
    logger.info("Testing expert annotation update")

    # Create an empty annotations object
    annotations = Annotations()

    # Add a pre-existing annotation for the same exercise
    exercise_id = "exercise-123"
    original_dt = datetime.now().isoformat()
    annotations.annotations[exercise_id] = ExerciseAnnotation(
        quickNotes="Original note", isCompleted=False, last_updated=original_dt
    )

    logger.debug(
        f"Initial annotation: {annotations.annotations[exercise_id].model_dump_json(indent=2)}"
    )

    # Update with expert annotations
    annotations.update_from_expert(str(sample_expert_annotations), expert_id="expert/test")

    # Get the updated exercise annotation
    exercise = annotations.annotations[exercise_id]
    logger.debug(f"Updated annotation: {exercise.model_dump_json(indent=2)}")

    # Verify the update
    assert exercise.quickNotes == "Test note"  # Should be updated
    assert exercise.isCompleted is True  # Should be updated
    assert exercise.last_updated == parse_datetime("2024-02-20T14:30:00Z")  # Should be updated

    # Verify metric values
    task_is_clear = exercise.metrics["task_is_clear"]["expert/test"]
    assert isinstance(task_is_clear.score, BooleanMetricValue)
    assert task_is_clear.score.value is True
