"""Tests for exercise formatting utilities."""

import pytest

from src.utils.exercise_formatting import exercise_to_string


def test_numerical_exercise():
    """Test formatting a numerical exercise."""
    exercise = {
        "uuid": "42ea2d40-0341-4b21-8efa-517ae31dd047",
        "answer_type": "numerical",
        "answer": {"value": 75.0, "unit": "Nm", "tolerance": 0.1},
        "problem": "Ein starrer Stab von 3 m Länge ist auf der linken Seite an einem festen Punkt befestigt.",
    }

    result = exercise_to_string(exercise)
    assert result == exercise["problem"]


def test_radio_button_exercise():
    """Test formatting a radio button exercise."""
    exercise = {
        "uuid": "dd22c8f5-ff8f-46f3-b107-3d405b326006",
        "answer_type": "radio_button",
        "options": [
            {"uuid": "1", "text": "200 J", "is_correct": False},
            {"uuid": "2", "text": "500 J", "is_correct": True},
            {"uuid": "3", "text": "1000 J", "is_correct": False},
        ],
        "problem": "Ein Kind mit einer Masse von 30 kg steht an der Spitze einer Rutsche.",
    }

    result = exercise_to_string(exercise)
    expected = (
        "Ein Kind mit einer Masse von 30 kg steht an der Spitze einer Rutsche.\n\n"
        "## Option 1\n200 J\n\n"
        "## Option 2\n500 J\n\n"
        "## Option 3\n1000 J"
    )
    assert result == expected


def test_invalid_exercise_type():
    """Test handling of invalid exercise type."""
    exercise = {"answer_type": "invalid_type", "problem": "Test problem"}

    with pytest.raises(ValueError, match="Unsupported answer type: invalid_type"):
        exercise_to_string(exercise)


def test_missing_problem():
    """Test handling of missing problem field."""
    exercise = {"answer_type": "numerical"}

    with pytest.raises(ValueError, match="Exercise must contain a 'problem' field"):
        exercise_to_string(exercise)


def test_missing_answer_type():
    """Test handling of missing answer type field."""
    exercise = {"problem": "Test problem"}

    with pytest.raises(ValueError, match="Exercise must contain an 'answer_type' field"):
        exercise_to_string(exercise)


def test_radio_button_missing_options():
    """Test handling of radio button exercise without options."""
    exercise = {"answer_type": "radio_button", "problem": "Test problem"}

    with pytest.raises(ValueError, match="Radio button exercise must contain 'options' field"):
        exercise_to_string(exercise)


def test_radio_button_empty_options():
    """Test handling of radio button exercise with empty options list."""
    exercise = {"answer_type": "radio_button", "problem": "Test problem", "options": []}

    with pytest.raises(ValueError, match="Radio button exercise must have at least one option"):
        exercise_to_string(exercise)


def test_radio_button_invalid_option():
    """Test handling of radio button exercise with invalid option."""
    exercise = {
        "answer_type": "radio_button",
        "problem": "Test problem",
        "options": [{"uuid": "1"}],  # Missing text field
    }

    with pytest.raises(ValueError, match="Option 1 is missing 'text' field"):
        exercise_to_string(exercise)


def test_non_dict_exercise():
    """Test handling of non-dictionary exercise."""
    with pytest.raises(ValueError, match="Exercise must be a dictionary"):
        exercise_to_string("not a dictionary")
