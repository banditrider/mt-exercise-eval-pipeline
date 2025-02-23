"""Tests for exercise formatting."""

from uuid import UUID

import pytest

from src.schemas.dataset_schema import (
    ExerciseOption,
    NumericalAnswer,
    NumericalExercise,
    RadiobuttonExercise,
)
from src.utils.evaluation import prepare_technique_data


def test_numerical_exercise_to_string():
    """Test formatting a numerical exercise."""
    exercise = NumericalExercise(
        uuid=UUID("12345678-1234-5678-1234-567812345678"),
        problem="What is 2+2?",
        answer_type="numerical",
        answer=NumericalAnswer(value=4.0),
    )
    result = exercise.to_string()
    assert result == "What is 2+2?"


def test_radio_button_exercise_to_string():
    """Test formatting a radio button exercise."""
    exercise = RadiobuttonExercise(
        uuid=UUID("12345678-1234-5678-1234-567812345678"),
        problem="Choose the correct answer:",
        answer_type="radio_button",
        options=[
            ExerciseOption(
                uuid=UUID("12345678-1234-5678-1234-567812345678"),
                text="Option A",
                is_correct=True,
            ),
            ExerciseOption(
                uuid=UUID("12345678-1234-5678-1234-567812345678"),
                text="Option B",
                is_correct=False,
            ),
        ],
    )
    result = exercise.to_string()
    assert result == "Choose the correct answer:\n\n## Option 1\nOption A\n\n## Option 2\nOption B"


def test_invalid_exercise_type():
    """Test that invalid exercise types raise appropriate errors."""
    with pytest.raises(ValueError):
        NumericalExercise(
            uuid=UUID("12345678-1234-5678-1234-567812345678"),
            problem="Test",
            answer_type="invalid",
        )

    with pytest.raises(ValueError):
        RadiobuttonExercise(
            uuid=UUID("12345678-1234-5678-1234-567812345678"),
            problem="Test",
            answer_type="invalid",
            options=[],
        )


def test_missing_problem():
    """Test handling of missing problem field."""
    exercise = {"answer_type": "numerical"}

    with pytest.raises(ValueError, match="Exercise must contain a 'problem' field"):
        exercise.to_string()


def test_missing_answer_type():
    """Test handling of missing answer type field."""
    exercise = {"problem": "Test problem"}

    with pytest.raises(ValueError, match="Exercise must contain an 'answer_type' field"):
        exercise.to_string()


def test_radio_button_missing_options():
    """Test handling of radio button exercise without options."""
    exercise = {"answer_type": "radio_button", "problem": "Test problem"}

    with pytest.raises(ValueError, match="Radio button exercise must contain 'options' field"):
        exercise.to_string()


def test_radio_button_empty_options():
    """Test handling of radio button exercise with empty options list."""
    exercise = {"answer_type": "radio_button", "problem": "Test problem", "options": []}

    with pytest.raises(ValueError, match="Radio button exercise must have at least one option"):
        exercise.to_string()


def test_radio_button_invalid_option():
    """Test handling of radio button exercise with invalid option."""
    exercise = {
        "answer_type": "radio_button",
        "problem": "Test problem",
        "options": [{"uuid": "1"}],  # Missing text field
    }

    with pytest.raises(ValueError, match="Option 1 is missing 'text' field"):
        exercise.to_string()


def test_non_dict_exercise():
    """Test handling of non-dictionary exercise."""
    non_dict_exercise = "not a dictionary"
    with pytest.raises(
        TypeError, match="Exercise must be a NumericalExercise or RadiobuttonExercise"
    ):
        prepare_technique_data(non_dict_exercise, {})
