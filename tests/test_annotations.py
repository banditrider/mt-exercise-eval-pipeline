"""Tests for annotation schema conversion functionality."""

import json
import logging
from datetime import datetime
from pathlib import Path

import pytest
from dateutil.parser import parse as parse_datetime
from pydantic import BaseModel

from src.schemas.automated_annotations_schema import (
    Annotations,
    ExerciseAnnotation,
    TechniqueAnnotation,
)
from src.schemas.metrics_schema import (
    BloomLevel,
    DifficultyLevel,
    ExerciseRelevance,
    validate_strict_bool,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class _BoolModel(BaseModel):
    """Helper Pydantic model for testing boolean conversion."""

    value: bool


def test_pydantic_boolean_conversion():
    """Test Pydantic's default boolean conversion behavior."""
    # Test valid conversions
    assert _BoolModel(value=True).value is True
    assert _BoolModel(value=False).value is False
    assert _BoolModel(value=1).value is True
    assert _BoolModel(value=0).value is False
    assert _BoolModel(value=1.0).value is True
    assert _BoolModel(value=0.0).value is False

    # Test invalid conversions
    with pytest.raises(ValueError):
        _BoolModel(value=2)  # Non 0/1 integers should fail
    with pytest.raises(ValueError):
        _BoolModel(value=1.5)  # Non 0.0/1.0 floats should fail
    with pytest.raises(ValueError):
        _BoolModel(value=-1)  # Negative numbers should fail


def test_boolean_conversion():
    """Test Python's built-in boolean conversion behavior."""
    # Test valid conversions
    assert bool(True) is True
    assert bool(False) is False
    assert bool(1) is True
    assert bool(0) is False
    assert bool(1.0) is True
    assert bool(0.0) is False

    # Test other numeric values (all non-zero values become True in Python)
    assert bool(2) is True
    assert bool(-1) is True
    assert bool(1.5) is True


def test_strict_boolean_validation():
    """Test our custom strict boolean validation."""
    # Test valid conversions
    assert validate_strict_bool(True) is True
    assert validate_strict_bool(False) is False
    assert validate_strict_bool(1) is True
    assert validate_strict_bool(0) is False
    assert validate_strict_bool(1.0) is True
    assert validate_strict_bool(0.0) is False
    assert validate_strict_bool("1") is True
    assert validate_strict_bool("0") is False

    # Test invalid conversions
    with pytest.raises(ValueError):
        validate_strict_bool(2)  # Non 0/1 integers should fail
    with pytest.raises(ValueError):
        validate_strict_bool(1.5)  # Non 0.0/1.0 floats should fail
    with pytest.raises(ValueError):
        validate_strict_bool(-1)  # Negative numbers should fail
    with pytest.raises(ValueError):
        validate_strict_bool("true")  # Invalid strings should fail
    with pytest.raises(ValueError):
        validate_strict_bool("false")  # Invalid strings should fail
    with pytest.raises(ValueError):
        validate_strict_bool("yes")  # Invalid strings should fail
    with pytest.raises(ValueError):
        validate_strict_bool("")  # Empty string should fail
    with pytest.raises(ValueError):
        validate_strict_bool(None)  # None should fail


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
    assert isinstance(task_is_clear.score, bool)
    assert task_is_clear.score is True

    task_is_solvable = exercise.metrics["task_is_solvable"]["expert/test"]
    assert isinstance(task_is_solvable.score, bool)
    assert task_is_solvable.score is False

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
    assert isinstance(task_is_clear.score, bool)
    assert task_is_clear.score is True


def test_enum_conversion():
    """Test enhanced enum value conversion."""
    # Test BloomLevel conversions for all valid values
    assert BloomLevel("1") == BloomLevel.REMEMBER
    assert BloomLevel(1) == BloomLevel.REMEMBER
    assert BloomLevel(1.0) == BloomLevel.REMEMBER
    assert BloomLevel("1.0") == BloomLevel.REMEMBER

    assert BloomLevel("2") == BloomLevel.UNDERSTAND
    assert BloomLevel(2) == BloomLevel.UNDERSTAND
    assert BloomLevel(2.0) == BloomLevel.UNDERSTAND
    assert BloomLevel("2.0") == BloomLevel.UNDERSTAND

    assert BloomLevel("3") == BloomLevel.APPLY
    assert BloomLevel(3) == BloomLevel.APPLY
    assert BloomLevel(3.0) == BloomLevel.APPLY
    assert BloomLevel("3.0") == BloomLevel.APPLY

    assert BloomLevel("4") == BloomLevel.ANALYZE
    assert BloomLevel(4) == BloomLevel.ANALYZE
    assert BloomLevel(4.0) == BloomLevel.ANALYZE
    assert BloomLevel("4.0") == BloomLevel.ANALYZE

    # Test DifficultyLevel conversions for boundary values
    assert DifficultyLevel("0") == DifficultyLevel.INTUITIVE
    assert DifficultyLevel(0) == DifficultyLevel.INTUITIVE
    assert DifficultyLevel(0.0) == DifficultyLevel.INTUITIVE
    assert DifficultyLevel("0.0") == DifficultyLevel.INTUITIVE

    assert DifficultyLevel("4") == DifficultyLevel.EXPERT
    assert DifficultyLevel(4) == DifficultyLevel.EXPERT
    assert DifficultyLevel(4.0) == DifficultyLevel.EXPERT
    assert DifficultyLevel("4.0") == DifficultyLevel.EXPERT

    # Test ExerciseRelevance conversions for boundary values
    assert ExerciseRelevance("0") == ExerciseRelevance.IRRELEVANT
    assert ExerciseRelevance(0) == ExerciseRelevance.IRRELEVANT
    assert ExerciseRelevance(0.0) == ExerciseRelevance.IRRELEVANT
    assert ExerciseRelevance("0.0") == ExerciseRelevance.IRRELEVANT

    assert ExerciseRelevance("2") == ExerciseRelevance.CENTRAL_THEME
    assert ExerciseRelevance(2) == ExerciseRelevance.CENTRAL_THEME
    assert ExerciseRelevance(2.0) == ExerciseRelevance.CENTRAL_THEME
    assert ExerciseRelevance("2.0") == ExerciseRelevance.CENTRAL_THEME

    # Test invalid values
    with pytest.raises(ValueError):
        BloomLevel(1.5)  # Non-integer float should fail
    with pytest.raises(ValueError):
        DifficultyLevel("invalid")  # Invalid string should fail
    with pytest.raises(ValueError):
        ExerciseRelevance(5)  # Out of range integer should fail


def test_metric_name_normalization():
    """Test that metric names are normalized to use underscores."""
    # Create an annotation with both dash and underscore metric names
    exercise = ExerciseAnnotation(
        metrics={
            "task-is-clear": {"llm-as-a-judge/test": TechniqueAnnotation(score=True)},
            "task_is_solvable": {"expert/test": TechniqueAnnotation(score=False)},
        }
    )

    # Serialize the annotation
    data = exercise.model_dump()

    # Check that all metric names use underscores
    assert "task_is_clear" in data["metrics"]
    assert "task-is-clear" not in data["metrics"]
    assert "task_is_solvable" in data["metrics"]

    # Test updating with dashed metric names
    exercise.update_from_expert(
        {
            "task-is-clear": True,
            "task_is_solvable": False,
        },
        expert_id="expert/test",
    )

    # Verify that metrics are stored with underscores
    assert "task_is_clear" in exercise.metrics
    assert "task-is-clear" not in exercise.metrics
    assert "task_is_solvable" in exercise.metrics
