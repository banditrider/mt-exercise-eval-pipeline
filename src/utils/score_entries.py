"""Utilities for handling score entries and score comparisons."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from tqdm.auto import tqdm

from src.schemas.dataset_schema import Dataset
from src.schemas.metrics_schema import (
    METRIC_TYPE_MAPPING,
    BloomLevel,
    DifficultyLevel,
    ExerciseRelevance,
    MetricEnum,
    validate_strict_bool,
)
from src.schemas.score_entry_schema import ScoreEntry
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_human_annotations(file_path: str) -> List[ScoreEntry]:
    """Load and process human annotations from a file.

    Args:
        file_path: Path to the human annotations JSON file

    Returns:
        List of ScoreEntry objects created from the annotations
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        entries = []
        # Load dataset to get exercise types
        dataset = Dataset.load()

        tqdm.write(f"Loading human annotations from {file_path}")
        annotations = data.get("annotations", {})
        tqdm.write(f"Found {len(annotations)} exercises in human annotations")

        for exercise_id, annotation in tqdm(
            annotations.items(), desc="Processing human annotations"
        ):
            if not annotation.get("isCompleted", False):
                logger.warning(
                    f"Warning: Annotation for exercise {exercise_id} is not complete; excluding it from analysis."
                )
                continue

            # Get exercise type from dataset
            exercise_entry = dataset.get_exercise_by_id(exercise_id)
            if not exercise_entry:
                logger.warning(f"Warning: Exercise {exercise_id} not found in dataset")
                continue

            answer_type = exercise_entry.exercise.answer_type
            date = exercise_entry.student_id.split("_")[0]
            student_id = exercise_entry.student_id
            ai_solution_generated = bool(
                exercise_entry.solution
            )  # The check for the solution object to be present suffices. There is 1 numerical exercise in the dataset where the unit is given as NO_SOLUTION even though a solution was generated. With this logic, we treat it correctly as a generated solution.
            chosen = exercise_entry.chosen
            forced_choice_with = (
                str(exercise_entry.forced_choice_with)
                if exercise_entry.forced_choice_with
                else None
            )

            # Get metrics from the MetricsAnnotation object
            metrics = annotation.get("metrics", {})
            if not metrics:
                logger.warning(f"Warning: No metrics found for exercise {exercise_id}")
                continue

            # Process each metric field from MetricsAnnotation
            for field_name, value in metrics.items():
                # Skip fields that are internal calculations
                if field_name in ["cognitive_demand_gap", "difficulty_gap"]:
                    continue

                # Determine score type and handle enum values
                if isinstance(value, bool):
                    score_type = "bool"
                elif isinstance(value, (int, float)):
                    score_type = type(value).__name__
                elif isinstance(value, str):
                    # Handle enum values (they're strings like "1", "2", etc.)
                    score_type = "str"
                else:
                    logger.warning(
                        f"Not implemented score type: {type(value)} for value: {value}; excluding it from analysis."
                    )
                    continue  # Skip unknown types

                # Normalize the score
                normalized_value = normalize_score(value, field_name)

                entries.append(
                    ScoreEntry(
                        raw_score=value,
                        score_type=score_type,
                        file_path=file_path,
                        exercise_id=exercise_id,
                        metric_id=field_name,
                        technique_id="expert/kortemeyer",
                        date=date,
                        answer_type=answer_type,
                        run_timestamp="",
                        normalized_score=normalized_value,
                        student_id=student_id,
                        ai_solution_generated=ai_solution_generated,
                        chosen=chosen,
                        forced_choice_with=forced_choice_with,
                    )
                )

        tqdm.write(f"Processed {len(entries)} total human annotation entries")
        return entries
    except Exception as e:
        tqdm.write(f"Error processing human annotations file: {str(e)}")
        import traceback

        tqdm.write(traceback.format_exc())
        return []


def find_result_files(run_dir: Path) -> List[str]:
    """Find all JSON result files in the given run directory.

    Args:
        run_dir: Path to the run directory (output/results/YYYY-MM-DD_HH-MM-SS/)

    Returns:
        List of paths to JSON result files
    """
    result_files = []

    # First count total files for progress bar
    total_files = sum(len(files) for _, _, files in os.walk(run_dir))

    with tqdm(total=total_files, desc="Discovering result files") as pbar:
        for root, _, files in os.walk(run_dir):
            for file in files:
                pbar.update(1)
                if file.endswith(".json") and not file.endswith(".json:Zone.Identifier"):
                    result_files.append(os.path.join(root, file))

    return result_files


def extract_scores(
    file_path: str,
    dataset: Dataset,
    exercise_cache: Dict[str, Tuple[str, str, str, bool, bool, Optional[str]]],
    run_timestamp: str,
) -> List[ScoreEntry]:
    """Extract scores and metadata from a result file.

    Args:
        file_path: Path to the result file
        dataset: Dataset instance to look up exercise details
        exercise_cache: Cache of exercise data (date, answer_type, student_id, ai_solution_generated, chosen, forced_choice_with) by exercise_id
        run_timestamp: Timestamp of the evaluation run
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        scores = []
        for evaluation in data.get("evaluations", []):
            score = evaluation.get("score")
            metric_id = evaluation.get("metric_id")

            # Skip entries without score or metric_id
            if score is None:
                logger.warning(f"Skipping evaluation in {file_path}: Missing score")
                continue
            if not metric_id:
                logger.warning(f"Skipping evaluation in {file_path}: Missing or empty metric_id")
                continue
            if metric_id not in METRIC_TYPE_MAPPING:
                logger.warning(
                    f"Skipping evaluation in {file_path}: Unknown metric_id: {metric_id}"
                )
                continue

            exercise_id = evaluation.get("exercise_id", "")
            technique_id = evaluation.get("technique_id", "")

            # Try to get exercise data from cache first
            if exercise_id not in exercise_cache:
                exercise_entry = dataset.get_exercise_by_id(exercise_id) if exercise_id else None

                if exercise_entry:
                    # Cache the exercise data
                    date = exercise_entry.student_id.split("_")[0]
                    answer_type = exercise_entry.exercise.answer_type
                    student_id = exercise_entry.student_id
                    ai_solution_generated = bool(exercise_entry.solution)
                    chosen = exercise_entry.chosen
                    forced_choice_with = (
                        str(exercise_entry.forced_choice_with)
                        if exercise_entry.forced_choice_with
                        else None
                    )
                    exercise_cache[exercise_id] = (
                        date,
                        answer_type,
                        student_id,
                        ai_solution_generated,
                        chosen,
                        forced_choice_with,
                    )
                else:
                    exercise_cache[exercise_id] = (
                        "",
                        "",
                        "",
                        False,
                        True,
                        None,
                    )  # Cache missing exercises too

            # Get data from cache
            date, answer_type, student_id, ai_solution_generated, chosen, forced_choice_with = (
                exercise_cache[exercise_id]
            )
            if date and answer_type:  # Only create entry if we have valid exercise data
                try:
                    # Determine the exact type of the score
                    score_type = type(score).__name__

                    # Extract latency for LLM techniques
                    latency = None
                    eval_details = evaluation.get("evaluation_details", {})
                    latency = (
                        eval_details.get("duration")
                        if eval_details.get("duration") is not None
                        else eval_details.get("evaluation_duration")
                    )

                    # Prepend run timestamp to technique_id
                    full_technique_id = f"{run_timestamp}/{technique_id}"

                    # Normalize the score - this may raise ValueError for invalid scores
                    normalized_value = normalize_score(score, metric_id)

                    scores.append(
                        ScoreEntry(
                            raw_score=score,
                            score_type=score_type,
                            file_path=file_path,
                            exercise_id=exercise_id,
                            metric_id=metric_id,
                            technique_id=full_technique_id,
                            date=date,
                            answer_type=answer_type,
                            latency=latency,
                            run_timestamp=run_timestamp,
                            normalized_score=normalized_value,
                            student_id=student_id,
                            ai_solution_generated=ai_solution_generated,
                            chosen=chosen,
                            forced_choice_with=forced_choice_with,
                        )
                    )
                except ValueError as e:
                    logger.warning(f"Skipping evaluation in {file_path}: {str(e)}")
                    continue

        return scores
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        tqdm.write(f"Error processing {file_path}: {str(e)}")
        return []


def process_result_files(result_files: List[str], run_timestamp: str) -> List[ScoreEntry]:
    """Process all result files and extract scores.

    Args:
        result_files: List of paths to result files
        run_timestamp: Timestamp of the evaluation run

    Returns:
        List of ScoreEntry objects
    """
    # Load dataset once for all files
    dataset = Dataset.load()

    # Initialize exercise cache
    exercise_cache: Dict[str, Tuple[str, str, str, bool, bool, Optional[str]]] = {}

    all_scores = []
    with tqdm(total=len(result_files), desc="Processing result files") as pbar:
        for file_path in result_files:
            scores = extract_scores(file_path, dataset, exercise_cache, run_timestamp)
            all_scores.extend(scores)
            pbar.update(1)

            # Show current progress in the description
            pbar.set_postfix(
                {"Total scores": len(all_scores), "Unique exercises": len(exercise_cache)}
            )

    return all_scores


def normalize_score(score: Any, metric_id: Optional[str] = None) -> Union[float, str, bool]:
    """Normalize a score value for comparison.

    Args:
        score: The score value to normalize
        metric_id: Optional metric ID to determine the expected type

    Returns:
        Normalized score value as float, str, or bool

    Raises:
        ValueError: If metric_id is empty, None, or not found in METRIC_TYPE_MAPPING
    """
    if not metric_id:  # Handles both None and empty string
        raise ValueError(
            f"Invalid metric_id: {metric_id}. Metric ID must be provided and non-empty."
        )

    # Get expected type from metric type mapping
    expected_type = METRIC_TYPE_MAPPING.get(metric_id)
    if expected_type is None:
        raise ValueError(
            f"Unknown metric_id: {metric_id}. Metric ID must be defined in METRIC_TYPE_MAPPING."
        )

    # Handle boolean metrics
    if expected_type == bool:
        try:
            return validate_strict_bool(score)
        except ValueError:
            return False  # Return False for invalid boolean values

    # Handle MetricEnum subclasses
    if isinstance(expected_type, type) and issubclass(expected_type, MetricEnum):
        try:
            # Use the MetricEnum's normalization logic
            normalized = expected_type._normalize_value(score)
            return normalized
        except Exception as e:
            raise ValueError(
                f"Failed to normalize enum value {score} for metric {metric_id}: {str(e)}"
            )

    # For all other types, preserve the original type
    if isinstance(score, (int, float, bool, str)):
        return score
    return str(score)


def basic_normalize_score(score: Any) -> Union[float, str, bool]:
    """Basic score normalization that attempts to convert numeric-like values to float.
    This is a utility function preserved for potential future use, but should be used
    with caution as it may lose type information.

    Args:
        score: The score value to normalize

    Returns:
        Normalized score value, with preference for float conversion when possible
    """
    if isinstance(score, (int, float)):
        return float(score)
    elif isinstance(score, str):
        try:
            return float(score)
        except ValueError:
            return score
    elif isinstance(score, bool):
        return score
    return str(score)


def scores_match(
    score1: Any, score2: Any, epsilon: float = 1e-6, metric_id: Optional[str] = None
) -> bool:
    """Compare two scores for equality, handling different types appropriately."""
    norm1 = normalize_score(score1, metric_id)
    norm2 = normalize_score(score2, metric_id)

    # Check if both values are of the same type
    if not (isinstance(norm1, type(norm2)) and isinstance(norm2, type(norm1))):
        return False

    if isinstance(norm1, float) and isinstance(norm2, float):
        return abs(norm1 - norm2) < epsilon

    return norm1 == norm2
