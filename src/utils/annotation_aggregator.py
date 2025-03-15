"""Utility for aggregating human and automated annotations."""

import json
from datetime import datetime
from pathlib import Path
from typing import Counter, Dict, List, Optional, Set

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
from src.schemas.metric_config_schema import MetricsConfig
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
    discarded_count: Dict[str, int] = {"no_solution_generated": 0, "answer_type_not_matching": 0}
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

        # Load metrics config for answer type validation
        metrics_file = config.evaluation.aggregation.metrics_file_for_lookup
        logger.info(f"Using metrics file for answer type validation: {metrics_file}")
        self.metrics_config = MetricsConfig.load(metrics_file)

        # Initialize a cache for metric answer types
        self.metric_answer_types_cache = {}

        # Add counters for tracking metric ID occurrences
        self.metric_id_counter = Counter()
        self.metric_id_sources = {"human": Counter(), "automated": Counter()}

    def _get_metric_answer_types(self, metric_id: str) -> List[str]:
        """Get applicable answer types for a metric with caching.

        Args:
            metric_id: The identifier for the metric

        Returns:
            A list of answer types that this metric applies to
        """
        normalized_id = normalize_metric_id(metric_id)
        if normalized_id not in self.metric_answer_types_cache:
            try:
                answer_types = self.metrics_config.get_metric_answer_types(normalized_id)
                self.metric_answer_types_cache[normalized_id] = answer_types
            except ValueError:
                logger.warning(
                    f"Metric {normalized_id} not found in config, allowing all answer types"
                )
                self.metric_answer_types_cache[normalized_id] = ["numerical", "radio_button"]
        return self.metric_answer_types_cache[normalized_id]

    def should_include_metric(self, metric_id: str) -> bool:
        """Check if a metric should be included in the aggregation."""
        if not self.only_eval_metrics:
            return True
        normalized_metric = normalize_metric_id(metric_id)
        return normalized_metric in self.only_eval_metrics

    def _add_score_entry(self, entry: ScoreEntry, source: str = "automated") -> None:
        """Add a single score entry to the aggregated annotations."""
        # Track the metric ID in our counter
        orig_metric_id = entry.metric_id
        norm_metric_id = normalize_metric_id(entry.metric_id)

        # Increment counters for both original and normalized formats
        self.metric_id_counter[orig_metric_id] += 1
        if orig_metric_id != norm_metric_id:
            self.metric_id_counter[norm_metric_id] += 1

        # Track the source of the metric (human or automated)
        self.metric_id_sources[source][orig_metric_id] += 1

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

        # Create entry key for potential discarded annotation tracking
        entry_key = f"{entry.exercise_id}/{metric_id}/{entry.technique_id}"

        # Check for llm_solution_is_correct in both formats
        is_llm_solution_metric = (
            norm_metric_id == "llm_solution_is_correct"
            or entry.metric_id == "llm-solution-is-correct"
            or entry.metric_id == "llm_solution_is_correct"
        )

        # Filter 1: Check if llm_solution_is_correct requires an AI solution (might already be filtered by the llm_as_a_judge method for non-expert annotations)
        if is_llm_solution_metric and not entry.ai_solution_generated:
            print(
                f"Discarding {entry.exercise_id} / {entry.technique_id} / {entry.ai_solution_generated}"
            )
            discarded_entry = {"key": entry_key, "value": entry.raw_score}
            self.aggregated.discarded_annotations["no_solution_generated"].append(discarded_entry)
            self.metrics.discarded_count["no_solution_generated"] += 1
            return

        # Filter 2: Check if answer type matches metric requirements
        valid_answer_types = self._get_metric_answer_types(metric_id)
        if entry.answer_type not in valid_answer_types:
            discarded_entry = {"key": entry_key, "value": entry.raw_score}
            self.aggregated.discarded_annotations["answer_type_not_matching"].append(
                discarded_entry
            )
            self.metrics.discarded_count["answer_type_not_matching"] += 1
            return

        if metric_id not in exercise_annotation.metrics:
            exercise_annotation.metrics[metric_id] = {}

        # Create technique annotation with additional metadata
        technique_annotation = TechniqueAnnotation(score_entry=entry)

        # Add additional metadata fields from the score entry
        if not technique_annotation.metadata:
            technique_annotation.metadata = {}

        # Add student_id and ai_solution_generated to metadata
        technique_annotation.metadata["student_id"] = entry.student_id
        technique_annotation.metadata["ai_solution_generated"] = str(entry.ai_solution_generated)
        technique_annotation.metadata["chosen"] = str(entry.chosen)
        if entry.forced_choice_with:
            technique_annotation.metadata["forced_choice_with"] = entry.forced_choice_with

        # Store the technique annotation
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
            self._add_score_entry(entry, source="automated")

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

    def get_metric_id_summary(self) -> str:
        """Get a summary of the metric ID occurrences during aggregation."""
        summary = []
        summary.append(f"Total unique metric IDs processed: {len(self.metric_id_counter)}")

        # Add detailed breakdown by source
        summary.append("\nMetric IDs from human annotations:")
        for metric_id, count in sorted(self.metric_id_sources["human"].items()):
            summary.append(f"  - {metric_id}: {count} occurrences")

        summary.append("\nMetric IDs from automated evaluations:")
        for metric_id, count in sorted(self.metric_id_sources["automated"].items()):
            summary.append(f"  - {metric_id}: {count} occurrences")

        # Add overall counts
        summary.append("\nOverall metric ID occurrences:")
        for metric_id, count in sorted(self.metric_id_counter.items()):
            summary.append(f"  - {metric_id}: {count} occurrences")

        return "\n".join(summary)

    def aggregate(self) -> Optional[Path]:
        """Run the aggregation process."""
        try:
            # Log that we're tracking metric IDs
            logger.info("Starting aggregation with metric ID tracking enabled")

            # Load human annotations using score_entries
            human_annotations_path = get_human_annotations_path(self.human_annotations_file)
            human_score_entries = load_score_entries(str(human_annotations_path))
            if human_score_entries:
                # Add each human score entry
                for entry in human_score_entries:
                    self._add_score_entry(entry, "human")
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

            # Log summary and metric ID counts
            logger.info("Aggregation complete. Summary:\n" + self.get_metrics_summary())
            logger.info("Metric ID occurrence statistics:\n" + self.get_metric_id_summary())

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

        # Add discarded statistics
        if self.metrics.discarded_count["no_solution_generated"] > 0:
            summary.append(
                f"Discarded due to no AI solution generated: {self.metrics.discarded_count['no_solution_generated']}"
            )
        if self.metrics.discarded_count["answer_type_not_matching"] > 0:
            summary.append(
                f"Discarded due to answer type not matching: {self.metrics.discarded_count['answer_type_not_matching']}"
            )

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
