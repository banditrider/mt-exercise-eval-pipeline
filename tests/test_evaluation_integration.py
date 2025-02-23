"""Integration tests for the evaluation pipeline."""

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from src.schemas.dataset_schema import Dataset
from src.utils.evaluation import run_evaluation
from src.utils.paths import get_data_dir


@pytest.fixture
def test_dataset() -> List[Dict[str, Any]]:
    """Load the two test exercises from dataset_subset.json."""
    dataset_path = get_data_dir() / "dataset_subset.json"
    with open(dataset_path, "r") as f:
        data = json.load(f)
        dataset = Dataset(entries=[Dataset.parse_obj(item) for item in data])

    # Filter for our two specific exercises
    target_ids = {"42ea2d40-0341-4b21-8efa-517ae31dd047", "dd22c8f5-ff8f-46f3-b107-3d405b326006"}
    return [entry.dict() for entry in dataset.entries if str(entry.exercise_id) in target_ids]


@pytest.mark.asyncio
@pytest.mark.integration
async def test_evaluation_pipeline_integration(
    test_dataset: List[Dict[str, Any]],
    tmp_path: Path,
) -> None:
    """Test the complete evaluation pipeline with two exercises.

    This test verifies that:
    1. The pipeline correctly processes two specific exercises
    2. The task-is-clear metric is evaluated using two models
    3. Results are properly aggregated and returned
    """
    # Create a temporary output directory
    output_dir = tmp_path / "eval_runs"
    output_dir.mkdir()

    # Run the evaluation with real API calls
    result = await run_evaluation(
        eval_config_path="data/eval_configs/eval_config_002.yaml",
        max_exercises=2,
        only_eval_metrics=["task-is-clear"],
        max_concurrent_tasks=2,
        batch_size=2,
        dataset=test_dataset,
    )

    # Verify the evaluation run metadata
    assert result.evaluation_run.num_exercises_evaluated == 2
    assert result.evaluation_run.num_metrics_evaluated == 1
    assert result.evaluation_run.num_errors == 0

    # Verify that each exercise was evaluated
    assert len(result.evaluations) == 2

    for exercise_eval in result.evaluations:
        # Verify exercise ID is one of our expected ones
        assert exercise_eval.exercise_id in {
            "42ea2d40-0341-4b21-8efa-517ae31dd047",
            "dd22c8f5-ff8f-46f3-b107-3d405b326006",
        }

        # Verify metric results
        assert len(exercise_eval.metric_results) == 1
        metric_result = exercise_eval.metric_results[0]
        assert metric_result.metric_id == "task-is-clear"

        # Verify evaluations (one per model)
        assert len(metric_result.evaluations) == 2
        for eval_result in metric_result.evaluations:
            assert eval_result.method == "llm-as-a-judge"
            assert eval_result.technique_id == "llm-as-a-judge/exercise-only-categorical"
            assert isinstance(
                eval_result.score, (bool, float)
            )  # Score should be a valid number or boolean
            assert eval_result.technique_metadata  # Should have metadata from the evaluation
