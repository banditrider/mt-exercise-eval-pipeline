"""Main script for analyzing annotations."""

import json
import re
from pathlib import Path
from typing import Dict, Optional

from src.analysis.advanced_statistics import AdvancedStatisticsAnalysis
from src.analysis.base import AnalysisRunner
from src.analysis.classification import ClassificationAnalysis
from src.analysis.correlation import CorrelationAnalysis
from src.analysis.statistics import StatisticsAnalysis
from src.config import config
from src.schemas.automated_annotations_schema import (
    Annotations,
    ExerciseAnnotation,
    TechniqueAnnotation,
    normalize_metric_id,
)
from src.utils.logger import get_logger
from src.utils.paths import get_output_dir

logger = get_logger(__name__)


def extract_timestamp(filename: str) -> Optional[str]:
    """Extract timestamp from filename.

    Args:
        filename: Name of the file (e.g., '2025-02-19_21-30-33_aggregated_annotations.json')

    Returns:
        Full timestamp string (e.g., '2025-02-19_21-30-33') or None if not found
    """
    match = re.match(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})_", filename)
    if match:
        return match.group(1)
    return None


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

        # Create annotations instance with proper validation
        annotations = Annotations()

        # Process each exercise annotation
        for exercise_id, exercise_data in data.get("annotations", {}).items():
            # Create exercise annotation
            exercise_annotation = ExerciseAnnotation(
                exercise_answer_type=exercise_data.get("exercise_answer_type"),
                quickNotes=exercise_data.get("quickNotes", ""),
                isCompleted=exercise_data.get("isCompleted", False),
                last_updated=exercise_data.get("last_updated"),
            )

            # Process metrics
            for metric_id, techniques in exercise_data.get("metrics", {}).items():
                # Normalize metric ID
                normalized_metric_id = normalize_metric_id(metric_id)
                exercise_annotation.metrics[normalized_metric_id] = {}

                # Process each technique
                for technique_id, technique_data in techniques.items():
                    try:
                        # Create technique annotation with proper validation
                        technique_annotation = TechniqueAnnotation(
                            metric_id=normalized_metric_id, score=technique_data.get("score")
                        )
                        exercise_annotation.metrics[normalized_metric_id][
                            technique_id
                        ] = technique_annotation
                    except ValueError as e:
                        logger.warning(
                            f"Error converting value for {normalized_metric_id}, technique {technique_id}: {e}"
                        )
                        continue

            annotations.annotations[exercise_id] = exercise_annotation

        return annotations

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
        # Try output directory first
        output_file = (
            get_output_dir()
            / "aggregated_annotations"
            / config.evaluation.analysis.aggregated_annotations_file
        )
        
        # If not found in output, try data directory
        if not output_file.exists():
            logger.info(f"File not found in output directory, checking data directory...")
            data_file = Path("data") / config.evaluation.analysis.aggregated_annotations_file
            if data_file.exists():
                logger.info(f"Found file in data directory, using: {data_file}")
                input_file = data_file
            else:
                logger.error(f"File not found in either output or data directory")
                return None
        else:
            input_file = output_file

        # Extract timestamp from input filename
        timestamp = extract_timestamp(input_file.name)
        if not timestamp:
            logger.error(f"Could not extract timestamp from input file: {input_file.name}")
            return None

        # Load annotations
        annotations = load_annotations(input_file)
        if not annotations:
            return None

        # Initialize analysis runner
        runner = AnalysisRunner()

        # Register analysis steps
        runner.register_step("statistics", StatisticsAnalysis())
        runner.register_step("correlation", CorrelationAnalysis())
        runner.register_step("classification", ClassificationAnalysis())
        runner.register_step("advanced_statistics", AdvancedStatisticsAnalysis())

        # Run analysis
        results = runner.run_analysis(annotations)

        # Save results using the same timestamp as input file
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
