"""Tests for evaluation functionality."""

from unittest.mock import MagicMock, patch

import pytest

from src.utils.evaluation import EvaluationError, evaluate_exercise


def test_evaluation_error_includes_traceback():
    """Test that evaluation errors include tracebacks when available."""
    # Mock the necessary configurations
    exercise = {"id": "test_id", "exercise": "test exercise"}
    metric_methods = {"test-metric": {"eval_techniques": ["test-technique"]}}
    technique_config = {
        "techniques": {
            "test-technique": {"config": {"models": ["test-model"], "prompt_id": "test-prompt"}}
        }
    }
    metrics_config = {
        "metrics": [
            {
                "metric_id": "test-metric",
                "short_title": "Test Metric",
                "rating": "test rating",
                "examples": "test examples",
                "rating_clarifications_and_guidelines": "test guidelines",
            }
        ]
    }

    # Mock the prompt loading to succeed
    mock_prompt = MagicMock()
    mock_prompt.template = "test template"

    # Create a function that will raise an exception with a traceback
    def mock_run_prompt(*args, **kwargs):
        def nested_function():
            raise ValueError("Test error for traceback")

        nested_function()

    # Patch the necessary dependencies
    with (
        patch("src.utils.evaluation.load_prompt", return_value=mock_prompt),
        patch("src.utils.evaluation.format_prompt", return_value="formatted prompt"),
        patch("src.utils.evaluation.run_prompt", side_effect=mock_run_prompt),
    ):

        # Run the evaluation, which should produce an error
        metric_results, errors = evaluate_exercise(
            exercise, metric_methods, technique_config, metrics_config
        )

        # Verify the results
        assert len(errors) == 1, "Should have one error"
        error = errors[0]

        # Check error structure
        assert isinstance(error, EvaluationError)
        assert error.exercise_id == "test_id"
        assert error.method_id == "test-technique"

        # Verify traceback content
        assert "Traceback (most recent call last):" in error.error_message
        assert "ValueError: Test error for traceback" in error.error_message
        assert "nested_function" in error.error_message

        # Verify the error message structure
        error_parts = error.error_message.split("\n\n")
        assert (
            len(error_parts) >= 2
        ), "Error message should have main message and traceback sections"
        assert error_parts[0] == "Test error for traceback", "Main error message should be first"
        assert error_parts[1].startswith(
            "Traceback:"
        ), "Traceback section should be properly labeled"
