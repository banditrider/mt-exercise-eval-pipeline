"""Utility for aggregating human and automated annotations."""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

from pydantic import BaseModel

from src.config import config
from src.schemas.automated_annotations_schema import (
    Annotations,
    ExerciseAnnotation,
    TechniqueAnnotation,
    normalize_metric_id,
)
from src.schemas.evaluation_schema import TaskResult
from src.schemas.human_annotations_schema import HumanAnnotations
from src.schemas.metrics_schema import METRIC_TYPE_MAPPING
from src.utils.logger import get_logger
from src.utils.paths import (
    get_dataset_path,
    get_human_annotations_path,
    get_output_dir,
    get_results_dir,
)
from src.utils.score_entries import (
    ScoreEntry,
    find_result_files,
    load_human_annotations as load_score_entries,
    process_result_files,
)

logger = get_logger(__name__)


class AggregationMetrics(BaseModel):
    """Track metrics during aggregation process."""

    total_exercises: int = 0
    metrics_coverage: Dict[str, int] = {}
    duplicate_techniques: int = 0
    errors: List[str] = []


class AnnotationAggregator:
    """Main aggregation logic."""

    def __init__(self):
        """Initialize the aggregator."""
        self.metrics = AggregationMetrics()
        self.aggregated = Annotations()
        self.run_folders = config.evaluation.aggregation.run_folders
        self.human_annotations_file = config.evaluation.aggregation.human_annotations_file
        # Get metrics to evaluate, normalizing them to use underscores
        self.only_eval_metrics = (
            {
                normalize_metric_id(metric)
                for metric in config.evaluation.aggregation.only_eval_metrics
            }
            if config.evaluation.aggregation.only_eval_metrics
            else set()
        )

    def should_include_metric(self, metric_id: str) -> bool:
        """Check if a metric should be included in the aggregation."""
        if not self.only_eval_metrics:
            return True
        normalized_metric = normalize_metric_id(metric_id)
        return normalized_metric in self.only_eval_metrics

    def _add_score_entry(self, entry: ScoreEntry) -> None:
        """Add a single score entry to the aggregated annotations."""
        # Skip if metric should not be included
        if not self.should_include_metric(entry.metric_id):
            return

        # Initialize exercise annotation if needed
        if entry.exercise_id not in self.aggregated.annotations:
            self.aggregated.annotations[entry.exercise_id] = ExerciseAnnotation(
                exercise_answer_type=entry.answer_type
            )

        # Get or create metrics dict for this exercise
        exercise_annotation = self.aggregated.annotations[entry.exercise_id]
        metric_id = normalize_metric_id(entry.metric_id)
        if metric_id not in exercise_annotation.metrics:
            exercise_annotation.metrics[metric_id] = {}

        # Create technique annotation
        technique_annotation = TechniqueAnnotation(score_entry=entry)
        exercise_annotation.metrics[metric_id][entry.technique_id] = technique_annotation

        # Update metrics coverage
        self.metrics.metrics_coverage[metric_id] = (
            self.metrics.metrics_coverage.get(metric_id, 0) + 1
        )

    def process_run_folder(self, run_folder: str) -> None:
        """Process a single run folder."""
        run_path = get_results_dir() / run_folder
        if not run_path.exists():
            error_msg = f"Run folder not found: {run_path}"
            logger.error(error_msg)
            self.metrics.errors.append(error_msg)
            return

        logger.info(f"Processing run folder: {run_folder}")

        # Find all result files
        result_files = find_result_files(run_path)
        if not result_files:
            logger.warning(f"No result files found in {run_folder}")
            return

        # Process result files using score_entries functionality
        score_entries = process_result_files(result_files, run_folder)

        # Add each score entry to our aggregated annotations
        for entry in score_entries:
            self._add_score_entry(entry)

    def _log_metric_filtering_info(self, available_metrics: Set[str]) -> None:
        """Log information about metric filtering."""
        # Normalize all available metrics
        normalized_available = {normalize_metric_id(m) for m in available_metrics}

        if not self.only_eval_metrics:
            logger.info("No metric filtering applied, using all available metrics:")
            for metric in sorted(available_metrics):
                logger.info(f"  - {metric}")
            return

        # Find metrics that were excluded
        excluded_metrics = {
            m for m in available_metrics if normalize_metric_id(m) not in self.only_eval_metrics
        }
        if excluded_metrics:
            logger.info(f"Excluded {len(excluded_metrics)} metrics based on only_eval_metrics:")
            for metric in sorted(excluded_metrics):
                logger.info(f"  - {metric}")

        # Find metrics that were requested but not available
        missing_metrics = {m for m in self.only_eval_metrics if m not in normalized_available}
        if missing_metrics:
            logger.warning(
                f"Found {len(missing_metrics)} requested metrics that are not available in the data:"
            )
            for metric in sorted(missing_metrics):
                logger.warning(f"  - {metric}")

        # Log metrics that will be included
        included_metrics = {
            m for m in available_metrics if normalize_metric_id(m) in self.only_eval_metrics
        }
        if included_metrics:
            logger.info(f"Will include {len(included_metrics)} metrics:")
            for metric in sorted(included_metrics):
                logger.info(f"  - {metric}")

    def aggregate(self) -> Optional[Path]:
        """Run the aggregation process."""
        try:
            # Load human annotations using score_entries
            human_annotations_path = get_human_annotations_path(self.human_annotations_file)
            human_score_entries = load_score_entries(str(human_annotations_path))
            if human_score_entries:
                # Add each human score entry
                for entry in human_score_entries:
                    self._add_score_entry(entry)
                self.metrics.total_exercises = len({e.exercise_id for e in human_score_entries})

            # Log metric filtering information
            logger.info("Checking metric filtering configuration...")
            all_available_metrics: Set[str] = set()
            for run_folder in self.run_folders:
                run_path = get_results_dir() / run_folder
                if run_path.exists():
                    all_available_metrics.update(
                        metric_dir.name for metric_dir in run_path.iterdir() if metric_dir.is_dir()
                    )
            self._log_metric_filtering_info(all_available_metrics)

            # Process each run folder
            for run_folder in self.run_folders:
                self.process_run_folder(run_folder)

            # Log summary
            logger.info("Aggregation complete. Summary:\n" + self.get_metrics_summary())

            # Save results
            return self.save_aggregated_annotations()

        except Exception as e:
            logger.error(f"Error during aggregation: {e}")
            return None

    def get_metrics_summary(self) -> str:
        """Get a summary of the aggregation metrics."""
        summary = []
        summary.append(f"Total exercises: {self.metrics.total_exercises}")
        summary.append("Metrics coverage:")
        for metric, count in sorted(self.metrics.metrics_coverage.items()):
            summary.append(f"  - {metric}: {count} evaluations")
        if self.metrics.duplicate_techniques:
            summary.append(f"Duplicate techniques handled: {self.metrics.duplicate_techniques}")
        if self.metrics.errors:
            summary.append("Errors:")
            for error in self.metrics.errors:
                summary.append(f"  - {error}")
        return "\n".join(summary)

    def save_aggregated_annotations(self) -> Path:
        """Save aggregated annotations to file."""
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_dir = get_output_dir() / "aggregated_annotations"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / f"{timestamp}_aggregated_annotations.json"
        with open(output_file, "w") as f:
            # Use model_dump with by_alias=True to ensure proper serialization
            json.dump(self.aggregated.model_dump(by_alias=True), f, indent=2, default=str)

        logger.info(f"Saved aggregated annotations to {output_file}")
        return output_file
