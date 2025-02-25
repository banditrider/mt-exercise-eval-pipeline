"""Integration test for the full evaluation pipeline."""

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import pytest

from src.analysis.analyze_annotations import run_analysis
from src.schemas.dataset_schema import Dataset
from src.utils.annotation_aggregator import AnnotationAggregator
from src.utils.evaluation import run_evaluation
from src.utils.paths import get_output_dir

EVAL_CONFIG_PATH = "data/eval_configs/eval_config_test_all_types.yaml"
MAX_EXERCISES = 1
ONLY_EVAL_METRICS = []  # ["task-is-clear"]


@pytest.fixture
def test_dataset() -> List[Dict[str, Any]]:
    """Load three test exercises from dataset_subset.json."""
    dataset = Dataset.load()
    # Take first 3 exercises
    return [entry.dict() for entry in dataset.entries[:MAX_EXERCISES]]


@pytest.mark.asyncio
@pytest.mark.integration
async def test_full_pipeline_integration(
    test_dataset: List[Dict[str, Any]],
    tmp_path: Path,
) -> None:
    """Test the complete pipeline from evaluation to analysis.

    This test:
    1. Runs evaluation on 3 exercises
    2. Aggregates the results
    3. Runs analysis on the aggregated results
    4. Cleans up generated outputs
    """
    # Create temporary output directories
    eval_output_dir = tmp_path / "eval_runs"
    eval_output_dir.mkdir()
    aggregated_dir = tmp_path / "aggregated_annotations"
    aggregated_dir.mkdir()
    analysis_dir = tmp_path / "analysis"
    analysis_dir.mkdir()

    try:
        # 1. Run evaluation
        result = await run_evaluation(
            eval_config_path=EVAL_CONFIG_PATH,
            max_exercises=MAX_EXERCISES,
            only_eval_metrics=ONLY_EVAL_METRICS,
            dataset=test_dataset,
        )

        # Verify evaluation results
        assert result.evaluation_run.num_exercises_evaluated == 3
        assert result.evaluation_run.num_metrics_evaluated == 1
        assert result.evaluation_run.num_errors == 0
        assert len(result.evaluations) == 3

        # 2. Aggregate annotations
        aggregator = AnnotationAggregator()
        aggregated_file = aggregator.aggregate()
        assert aggregated_file is not None
        assert aggregated_file.exists()

        # Verify aggregated results
        with open(aggregated_file, "r") as f:
            aggregated_data = json.load(f)
        assert len(aggregated_data["annotations"]) > 0

        # 3. Run analysis
        analysis_file = run_analysis()
        assert analysis_file is not None
        assert analysis_file.exists()

        # Verify analysis results
        with open(analysis_file, "r") as f:
            analysis_data = json.load(f)
        assert "statistics" in analysis_data
        assert "correlation" in analysis_data
        assert "classification" in analysis_data
        assert "advanced_statistics" in analysis_data

    finally:
        # Only remove files/dirs created during this test
        if result and result.run_output_folder_path:
            run_dir = Path(result.run_output_folder_path)
            if run_dir.exists():
                shutil.rmtree(run_dir)

        if aggregated_file and aggregated_file.exists():
            aggregated_file.unlink()

        if analysis_file and analysis_file.exists():
            analysis_file.unlink()
