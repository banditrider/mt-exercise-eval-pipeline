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
from src.schemas.metrics_schema import METRIC_TYPE_MAPPING, validate_strict_bool
from src.utils.logger import get_logger
from src.utils.paths import (
    get_dataset_path,
    get_human_annotations_path,
    get_output_dir,
    get_results_dir,
)

logger = get_logger(__name__)


class AggregationMetrics(BaseModel):
    """Track metrics during aggregation process."""

    total_exercises: int = 0
    metrics_coverage: Dict[str, int] = {}
    duplicate_techniques: int = 0
    errors: List[str] = []


class ResultProcessor:
    """Handle result file processing and validation."""

    def __init__(self):
        """Initialize the result processor."""
        # Track seen techniques per exercise and metric
        self.seen_techniques: Dict[str, Dict[str, Set[str]]] = (
            {}
        )  # exercise_id -> metric_id -> set of technique_ids

    def validate_result(self, result: TaskResult) -> bool:
        """Validate a task result.

        Args:
            result: The task result to validate

        Returns:
            True if valid, False otherwise
        """
        try:
            if not result.evaluations:
                logger.warning(f"No evaluations in result: {result.task_id}")
                return False
            return True
        except Exception as e:
            logger.error(f"Error validating result: {e}")
            return False

    def check_duplicates(self, exercise_id: str, metric_id: str, technique_id: str) -> bool:
        """Check if a technique ID has been seen before for a metric within an exercise.

        Args:
            exercise_id: The exercise ID
            metric_id: The metric ID
            technique_id: The technique ID

        Returns:
            True if duplicate within this exercise, False otherwise
        """
        # Initialize dictionaries if needed
        if exercise_id not in self.seen_techniques:
            self.seen_techniques[exercise_id] = {}
        if metric_id not in self.seen_techniques[exercise_id]:
            self.seen_techniques[exercise_id][metric_id] = set()

        # Check if technique is duplicate within this exercise
        if technique_id in self.seen_techniques[exercise_id][metric_id]:
            return True

        self.seen_techniques[exercise_id][metric_id].add(technique_id)
        return False

    def modify_technique_id(self, technique_id: str, timestamp: str) -> str:
        """Modify a technique ID to include a timestamp.

        Args:
            technique_id: Original technique ID
            timestamp: Timestamp to prepend

        Returns:
            Modified technique ID
        """
        return f"{timestamp}_{technique_id}"


class AnnotationAggregator:
    """Main aggregation logic."""

    def __init__(self):
        """Initialize the aggregator."""
        self.metrics = AggregationMetrics()
        self.processor = ResultProcessor()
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
        # Load dataset for answer type lookup
        self.exercise_answer_types = self._load_exercise_answer_types()

    def _load_exercise_answer_types(self) -> Dict[str, str]:
        """Load exercise answer types from dataset.json.

        Returns:
            Dictionary mapping exercise IDs to their answer types
        """
        answer_types = {}
        try:
            dataset_path = get_dataset_path()
            logger.info(f"Loading dataset from {dataset_path}")
            with open(dataset_path, "r") as f:
                dataset = json.load(f)

            for entry in dataset:
                exercise_id = entry.get("exercise_uuid")
                if exercise_id and "exercise" in entry:
                    answer_type = entry["exercise"].get("answer_type")
                    if answer_type:
                        answer_types[exercise_id] = answer_type

            logger.info(f"Loaded {len(answer_types)} exercise answer types from dataset")
            return answer_types

        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            return {}

    def should_include_metric(self, metric_id: str) -> bool:
        """Check if a metric should be included in the aggregation.

        Args:
            metric_id: The metric ID to check

        Returns:
            True if the metric should be included, False otherwise
        """
        # If no specific metrics are configured, include all
        if not self.only_eval_metrics:
            return True

        # Normalize the metric ID for comparison
        normalized_metric = normalize_metric_id(metric_id)
        return normalized_metric in self.only_eval_metrics

    def load_human_annotations(self) -> Optional[HumanAnnotations]:
        """Load human annotations from file.

        Returns:
            Loaded human annotations or None if error
        """
        try:
            annotations_path = get_human_annotations_path(self.human_annotations_file)
            logger.info(f"Loading human annotations from {annotations_path}")

            with open(annotations_path, "r") as f:
                data = json.load(f)
                return HumanAnnotations.model_validate(data)
        except Exception as e:
            logger.error(f"Error loading human annotations: {e}")
            self.metrics.errors.append(f"Failed to load human annotations: {str(e)}")
            return None

    def _log_metric_filtering_info(self, available_metrics: Set[str]) -> None:
        """Log information about metric filtering.

        Args:
            available_metrics: Set of metrics available in the data
        """
        # Normalize all available metrics
        normalized_available = {normalize_metric_id(m) for m in available_metrics}

        if not self.only_eval_metrics:
            logger.info("No metric filtering applied, using all available metrics:")
            for metric in sorted(available_metrics):
                logger.info(f"  - {metric}")
            return

        # Find metrics that were excluded (using original names for display)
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

    def process_result_file(self, result_file: Path, run_folder: str) -> None:
        """Process a single result file.

        Args:
            result_file: Path to the result file
            run_folder: Name of the run folder
        """
        try:
            with open(result_file, "r") as f:
                result = TaskResult.model_validate(json.load(f))

            if not self.processor.validate_result(result):
                self.metrics.errors.append(f"Invalid result in {result_file}")
                return

            # Get metric and exercise IDs
            metric_id = normalize_metric_id(result.technique_meta.metric_id)  # Normalize metric ID

            # Skip if metric should not be included
            if not self.should_include_metric(metric_id):
                return

            exercise_id = result.technique_meta.exercise_id
            # Always prepend run folder to technique_id
            technique_id = result.technique_meta.technique_id
            extended_technique_id = f"{run_folder}/{technique_id}"

            # Check for duplicates (using the full extended_technique_id with run folder)
            if self.processor.check_duplicates(exercise_id, metric_id, extended_technique_id):
                logger.warning(
                    f"Duplicate technique {extended_technique_id} found for exercise {exercise_id}, metric {metric_id}"
                )
                self.metrics.duplicate_techniques += 1
                return  # Skip duplicates entirely

            # Update metrics coverage
            self.metrics.metrics_coverage[metric_id] = (
                self.metrics.metrics_coverage.get(metric_id, 0) + 1
            )

            # Initialize exercise annotation if needed
            if exercise_id not in self.aggregated.annotations:
                self.aggregated.annotations[exercise_id] = ExerciseAnnotation(
                    exercise_answer_type=self.exercise_answer_types.get(exercise_id)
                )

            # Add evaluations
            exercise_annotation = self.aggregated.annotations[exercise_id]
            for eval in result.evaluations:
                if metric_id not in exercise_annotation.metrics:
                    exercise_annotation.metrics[metric_id] = {}

                try:
                    # Create a new TechniqueAnnotation with proper validation
                    technique_annotation = TechniqueAnnotation(
                        metric_id=metric_id, score=eval.score
                    )
                    exercise_annotation.metrics[metric_id][
                        extended_technique_id
                    ] = technique_annotation
                except ValueError as e:
                    logger.warning(f"Invalid value for metric {metric_id}: {e}")
                    continue

        except Exception as e:
            error_msg = f"Error processing {result_file}: {str(e)}"
            logger.error(error_msg)
            self.metrics.errors.append(error_msg)

    def process_run_folder(self, run_folder: str) -> None:
        """Process a single run folder.

        Args:
            run_folder: Name of the run folder
        """
        run_path = get_results_dir() / run_folder
        if not run_path.exists():
            error_msg = f"Run folder not found: {run_path}"
            logger.error(error_msg)
            self.metrics.errors.append(error_msg)
            return

        logger.info(f"Processing run folder: {run_folder}")
        metrics_found = set()

        # Process each metric directory
        for metric_dir in run_path.iterdir():
            if not metric_dir.is_dir():
                continue

            metrics_found.add(metric_dir.name)
            logger.debug(f"Processing metric: {metric_dir.name}")

            # Process each method directory
            for method_dir in metric_dir.iterdir():
                if not method_dir.is_dir():
                    continue

                # Process each result file
                for result_file in method_dir.iterdir():
                    if not result_file.is_file() or not result_file.suffix == ".json":
                        continue

                    self.process_result_file(result_file, run_folder)

        logger.info(f"Found metrics in {run_folder}: {sorted(list(metrics_found))}")

    def get_metrics_summary(self) -> str:
        """Get a summary of the aggregation metrics.

        Returns:
            Formatted summary string
        """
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
        """Save aggregated annotations to file.

        Returns:
            Path to the saved file
        """
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_dir = get_output_dir() / "aggregated_annotations"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / f"{timestamp}_aggregated_annotations.json"
        with open(output_file, "w") as f:
            json.dump(self.aggregated.model_dump(), f, indent=2, default=str)

        logger.info(f"Saved aggregated annotations to {output_file}")
        return output_file

    def aggregate(self) -> Optional[Path]:
        """Run the aggregation process.

        Returns:
            Path to the output file if successful, None otherwise
        """
        try:
            # Load human annotations
            human_annotations = self.load_human_annotations()
            if human_annotations:
                # Initialize with human annotations
                self.aggregated = Annotations.from_expert_annotations(
                    str(get_human_annotations_path(self.human_annotations_file))
                )
                self.metrics.total_exercises = len(human_annotations.annotations)

            # Log metric filtering information before processing
            logger.info("Checking metric filtering configuration...")
            all_available_metrics: Set[str] = set()
            for run_folder in self.run_folders:
                run_path = get_results_dir() / run_folder
                if run_path.exists():
                    # Add metrics from each run folder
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

    def process_human_annotations(self, human_annotations: HumanAnnotations) -> None:
        """Process human annotations.

        Args:
            human_annotations: Human annotations to process
        """
        logger.info("Processing human annotations")

        for exercise_id, annotation in human_annotations.annotations.items():
            # Initialize exercise annotation if needed
            if exercise_id not in self.aggregated.annotations:
                self.aggregated.annotations[exercise_id] = ExerciseAnnotation(
                    exercise_answer_type=self.exercise_answer_types.get(exercise_id)
                )

            # Add human annotations
            exercise_annotation = self.aggregated.annotations[exercise_id]
            for metric_id, value in annotation.metrics.items():
                # Normalize metric ID
                metric_id = normalize_metric_id(metric_id)

                # Skip if metric should not be included
                if not self.should_include_metric(metric_id):
                    continue

                if metric_id not in exercise_annotation.metrics:
                    exercise_annotation.metrics[metric_id] = {}

                try:
                    # Create technique annotation with proper validation
                    technique_annotation = TechniqueAnnotation(metric_id=metric_id, score=value)
                    exercise_annotation.metrics[metric_id]["human"] = technique_annotation
                except ValueError as e:
                    logger.warning(f"Error converting value for {metric_id}: {e}")
                    continue

            # Update metadata
            exercise_annotation.quickNotes = annotation.quickNotes
            exercise_annotation.isCompleted = annotation.isCompleted
            exercise_annotation.last_updated = annotation.last_updated

    def load_existing_aggregation(self, aggregation_file: Path) -> None:
        """Load existing aggregation from file.

        Args:
            aggregation_file: Path to the aggregation file
        """
        logger.info(f"Loading existing aggregation from {aggregation_file}")

        try:
            with open(aggregation_file, "r") as f:
                data = json.load(f)

            # Load annotations
            for exercise_id, exercise_data in data.get("annotations", {}).items():
                # Initialize exercise annotation
                exercise_annotation = ExerciseAnnotation(
                    exercise_answer_type=self.exercise_answer_types.get(exercise_id),
                    quickNotes=exercise_data.get("quickNotes", ""),
                    isCompleted=exercise_data.get("isCompleted", False),
                    last_updated=exercise_data.get("last_updated", datetime.now().isoformat()),
                )

                # Load metrics
                metrics = exercise_data.get("metrics", {})
                filtered_metrics = {}  # Create a new dict for filtered metrics
                for metric_id, techniques in metrics.items():
                    # Normalize metric ID
                    normalized_metric_id = normalize_metric_id(metric_id)

                    # Skip if metric should not be included
                    if not self.should_include_metric(normalized_metric_id):
                        logger.debug(
                            f"Skipping metric {metric_id} as it's not in only_eval_metrics"
                        )
                        continue

                    # Process each technique annotation
                    filtered_techniques = {}
                    for technique_id, technique_data in techniques.items():
                        try:
                            # Create technique annotation with proper validation
                            technique_annotation = TechniqueAnnotation(
                                metric_id=normalized_metric_id, score=technique_data.get("score")
                            )
                            filtered_techniques[technique_id] = technique_annotation
                        except ValueError as e:
                            logger.warning(
                                f"Error converting value for {normalized_metric_id}, technique {technique_id}: {e}"
                            )
                            continue

                    if filtered_techniques:  # Only add if we have valid techniques
                        filtered_metrics[normalized_metric_id] = filtered_techniques

                exercise_annotation.metrics = filtered_metrics
                self.aggregated.annotations[exercise_id] = exercise_annotation

            # Load metrics
            self.metrics = AggregationMetrics.model_validate(data.get("metrics", {}))

        except Exception as e:
            error_msg = f"Error loading aggregation from {aggregation_file}: {str(e)}"
            logger.error(error_msg)
            self.metrics.errors.append(error_msg)
