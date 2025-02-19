"""Main script for analyzing annotations."""

import json
from pathlib import Path
from typing import Dict, Optional

from src.analysis.base import AnalysisRunner
from src.analysis.correlation import CorrelationAnalysis
from src.analysis.statistics import StatisticsAnalysis
from src.config import config
from src.schemas.automated_annotations_schema import Annotations
from src.utils.logger import get_logger
from src.utils.paths import get_output_dir

logger = get_logger(__name__)


def load_annotations(file_path: Path) -> Optional[Annotations]:
    """Load annotations from file.

    Args:
        file_path: Path to the annotations file

    Returns:
        Loaded annotations or None if error
    """
    try:
        logger.info(f"Loading annotations from {file_path}")
        with open(file_path, "r") as f:
            data = json.load(f)
        return Annotations.model_validate(data)
    except Exception as e:
        logger.error(f"Error loading annotations: {e}")
        return None


def save_analysis_results(results: Dict, timestamp: str) -> Optional[Path]:
    """Save analysis results to file.

    Args:
        results: Analysis results to save
        timestamp: Timestamp for the output file name

    Returns:
        Path to the saved file or None if error
    """
    try:
        output_dir = get_output_dir() / "analysis"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / f"{timestamp}_analysis.json"
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Saved analysis results to {output_file}")
        return output_file
    except Exception as e:
        logger.error(f"Error saving analysis results: {e}")
        return None


def run_analysis() -> Optional[Path]:
    """Run the analysis pipeline.

    Returns:
        Path to the output file if successful, None otherwise
    """
    try:
        # Get input file path
        input_file = (
            get_output_dir()
            / "aggregated_annotations"
            / config.evaluation.analysis.aggregated_annotations_file
        )

        # Load annotations
        annotations = load_annotations(input_file)
        if not annotations:
            return None

        # Initialize analysis runner
        runner = AnalysisRunner()

        # Register analysis steps
        runner.register_step("statistics", StatisticsAnalysis())
        runner.register_step("correlation", CorrelationAnalysis())

        # Run analysis
        results = runner.run_analysis(annotations)

        # Save results
        timestamp = input_file.stem.split("_")[0]  # Use same date as input file
        return save_analysis_results(results, timestamp)

    except Exception as e:
        logger.error(f"Error during analysis: {e}")
        return None


if __name__ == "__main__":
    output_file = run_analysis()
    if output_file:
        logger.info("Analysis completed successfully")
    else:
        logger.error("Analysis failed")
