#!/usr/bin/env python3
"""Analyze evaluation scores from result files.

This script analyzes score distributions and statistics from evaluation result files.
It expects a timestamp of an evaluation run (YYYY-MM-DD_HH-MM-SS) and will look for
results in the standard output directory. It can also analyze human annotations
from a specified file.

Example usage:
    # Analyze latest evaluation results
    poetry run analyze-scores 2024-02-21_15-45-05

    # Show more examples per unique value
    poetry run analyze-scores 2024-02-21_15-45-05 --num-examples 5

    # Include human annotations
    poetry run analyze-scores 2024-02-21_15-45-05 --human-annotations data/human/human_annotation_final_sanity.json

The script will:
1. Find all JSON result files in the specified run directory
2. Load human annotations if specified
3. Extract and group scores by metric-technique combination
4. Calculate statistics (mean, std, min, max) for numeric scores
5. Display a summary table and example files for highest/lowest scores
"""

import argparse
import json
import logging
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple, Union

import numpy as np
from tqdm.auto import tqdm

from src.schemas.dataset_schema import Dataset
from src.schemas.metric_config_schema import MetricsConfig
from src.schemas.metrics_schema import (
    METRIC_TYPE_MAPPING,
    BloomLevel,
    DifficultyLevel,
    ExerciseRelevance,
    MetricEnum,
    validate_strict_bool,
)
from src.utils.logger import get_logger
from src.utils.paths import get_output_dir, get_run_dir

logger = get_logger(__name__)


class ScoreEntry(NamedTuple):
    """Represents a single score entry with its metadata."""

    score: Any
    score_type: str  # Type of the score (e.g., 'int', 'float', 'str', 'bool')
    file_path: str
    exercise_id: str
    metric_id: str
    technique_id: str
    date: str  # Date extracted from student_id
    answer_type: str  # Type of exercise (numerical or radio_button)
    latency: Optional[float] = None  # Latency in seconds for LLM techniques
    run_timestamp: str = ""  # Timestamp of the evaluation run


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

                entries.append(
                    ScoreEntry(
                        score=value,
                        score_type=score_type,
                        file_path=file_path,
                        exercise_id=exercise_id,
                        metric_id=field_name,
                        technique_id="expert/kortemeyer",
                        date=date,
                        answer_type=answer_type,
                        run_timestamp="",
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
    file_path: str, dataset: Dataset, exercise_cache: Dict[str, Tuple[str, str]], run_timestamp: str
) -> List[ScoreEntry]:
    """Extract scores and metadata from a result file.

    Args:
        file_path: Path to the result file
        dataset: Dataset instance to look up exercise details
        exercise_cache: Cache of exercise data (date, answer_type) by exercise_id
        run_timestamp: Timestamp of the evaluation run
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        scores = []
        for evaluation in data.get("evaluations", []):
            score = evaluation.get("score")
            if score is not None:
                exercise_id = evaluation.get("exercise_id", "")
                technique_id = evaluation.get("technique_id", "")

                # Try to get exercise data from cache first
                if exercise_id not in exercise_cache:
                    exercise_entry = (
                        dataset.get_exercise_by_id(exercise_id) if exercise_id else None
                    )
                    if exercise_entry:
                        # Cache the exercise data
                        date = exercise_entry.student_id.split("_")[0]
                        answer_type = exercise_entry.exercise.answer_type
                        exercise_cache[exercise_id] = (date, answer_type)
                    else:
                        exercise_cache[exercise_id] = ("", "")  # Cache missing exercises too

                # Get data from cache
                date, answer_type = exercise_cache[exercise_id]
                if date and answer_type:  # Only create entry if we have valid exercise data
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

                    scores.append(
                        ScoreEntry(
                            score=score,
                            score_type=score_type,
                            file_path=file_path,
                            exercise_id=exercise_id,
                            metric_id=evaluation.get("metric_id", ""),
                            technique_id=full_technique_id,
                            date=date,
                            answer_type=answer_type,
                            latency=latency,
                            run_timestamp=run_timestamp,
                        )
                    )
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
    exercise_cache: Dict[str, Tuple[str, str]] = {}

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
    """
    # If no metric_id provided, use basic normalization
    if metric_id is None:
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

    # Get expected type from metric type mapping
    expected_type = METRIC_TYPE_MAPPING.get(metric_id)
    if expected_type is None:
        # If metric_id not found in mapping, use basic normalization
        return normalize_score(score)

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
        except Exception:
            return str(score)

    # Fallback to basic normalization
    return normalize_score(score)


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


def calculate_agreement(
    entries1: List[ScoreEntry], entries2: List[ScoreEntry]
) -> Tuple[float, int]:
    """Calculate agreement percentage between two lists of score entries.

    Returns:
        Tuple of (agreement_percentage, total_comparisons)
    """
    # Create dictionary of scores by exercise_id for quick lookup
    scores1 = {e.exercise_id: e.score for e in entries1}
    scores2 = {e.exercise_id: e.score for e in entries2}

    # Get metric_id from first entry (all entries in a list should have the same metric_id)
    metric_id = entries1[0].metric_id if entries1 else None

    # Find common exercise IDs
    common_ids = set(scores1.keys()) & set(scores2.keys())
    if not common_ids:
        return 0.0, 0

    # Count matches
    matches = sum(
        1 for eid in common_ids if scores_match(scores1[eid], scores2[eid], metric_id=metric_id)
    )
    return (matches / len(common_ids) * 100), len(common_ids)


def calculate_precision_recall_f1(
    true_positives: int, false_positives: int, false_negatives: int
) -> Tuple[float, float, float]:
    """Calculate precision, recall, and F1 score.

    Args:
        true_positives: Number of true positives
        false_positives: Number of false positives
        false_negatives: Number of false negatives

    Returns:
        Tuple of (precision, recall, f1)
    """
    precision = (
        true_positives / (true_positives + false_positives)
        if (true_positives + false_positives) > 0
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if (true_positives + false_negatives) > 0
        else 0.0
    )
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def calculate_boolean_metrics(
    entries1: List[ScoreEntry], entries2: List[ScoreEntry]
) -> Tuple[float, float, float]:
    """Calculate precision, recall, and F1 score for boolean metrics.

    Args:
        entries1: First list of score entries
        entries2: Second list of score entries (typically expert annotations)

    Returns:
        Tuple of (precision, recall, f1)
    """
    # Log initial counts
    logger.info(f"Initial entries - Technique: {len(entries1)}, Expert: {len(entries2)}")

    # Create dictionary of normalized scores by exercise_id for quick lookup
    scores1 = {}
    scores2 = {}

    # First normalize all scores and filter out non-boolean values
    for entry in entries1:
        score = normalize_score(entry.score, entry.metric_id)
        if score in (True, False):  # Only accept actual boolean values
            scores1[entry.exercise_id] = score

    for entry in entries2:
        score = normalize_score(entry.score, entry.metric_id)
        if score in (True, False):  # Only accept actual boolean values
            scores2[entry.exercise_id] = score

    logger.info(
        f"After normalization and boolean filtering - Technique: {len(scores1)}, Expert: {len(scores2)}"
    )
    logger.debug(f"Technique exercise IDs: {list(scores1.keys())[:5]} ...")
    logger.debug(f"Expert exercise IDs: {list(scores2.keys())[:5]} ...")

    # Find common exercise IDs
    common_ids = set(scores1.keys()) & set(scores2.keys())
    if not common_ids:
        logger.warning("No common exercise IDs found between entries")
        return 0.0, 0.0, 0.0

    logger.info(f"Found {len(common_ids)} common exercises for boolean metric")
    logger.debug(f"Sample of common IDs: {list(common_ids)[:5]} ...")

    # Count true positives, false positives, and false negatives
    true_positives = 0
    false_positives = 0
    false_negatives = 0

    for eid in common_ids:
        score1 = scores1[eid]
        score2 = scores2[eid]

        if score2 is True:  # Expert says True
            if score1 is True:
                true_positives += 1
            else:
                false_negatives += 1
        else:  # Expert says False
            if score1 is True:
                false_positives += 1

    logger.info(f"Boolean metrics: TP={true_positives}, FP={false_positives}, FN={false_negatives}")
    logger.info(
        f"Expert scores - True: {sum(1 for eid in common_ids if scores2[eid] is True)}, False: {sum(1 for eid in common_ids if scores2[eid] is False)}"
    )
    logger.info(
        f"Technique scores - True: {sum(1 for eid in common_ids if scores1[eid] is True)}, False: {sum(1 for eid in common_ids if scores1[eid] is False)}"
    )

    # Sample some scores for debugging
    sample_size = min(5, len(common_ids))
    sample_ids = list(common_ids)[:sample_size]
    for eid in sample_ids:
        logger.debug(f"Exercise {eid}: Expert={scores2[eid]}, Technique={scores1[eid]}")

    return calculate_precision_recall_f1(true_positives, false_positives, false_negatives)


def calculate_enum_metrics(
    entries1: List[ScoreEntry], entries2: List[ScoreEntry]
) -> Tuple[float, float, float]:
    """Calculate macro-averaged precision, recall, and F1 score for enum metrics.

    Args:
        entries1: First list of score entries
        entries2: Second list of score entries (typically expert annotations)

    Returns:
        Tuple of (macro_precision, macro_recall, macro_f1)
    """
    # Create dictionary of normalized scores by exercise_id for quick lookup
    scores1 = {e.exercise_id: normalize_score(e.score, e.metric_id) for e in entries1}
    scores2 = {e.exercise_id: normalize_score(e.score, e.metric_id) for e in entries2}

    # Find common exercise IDs
    common_ids = set(scores1.keys()) & set(scores2.keys())
    if not common_ids:
        logger.warning("No common exercise IDs found between entries")
        return 0.0, 0.0, 0.0

    logger.info(f"Found {len(common_ids)} common exercises for enum metric")

    # Get all unique values from expert annotations (entries2)
    expert_values = set()
    for eid in common_ids:
        score2 = scores2[eid]
        if score2 is not None:
            expert_values.add(score2)

    # Remove special values like 'not_set', 'nA', 'invalid'
    special_values = {"not_set", "nA", "invalid", None}
    valid_values = {v for v in expert_values if str(v).lower() not in special_values}

    if not valid_values:
        logger.warning("No valid values found after filtering special values")
        return 0.0, 0.0, 0.0

    logger.info(f"Found {len(valid_values)} valid unique values: {valid_values}")

    # Calculate metrics for each value
    precisions = []
    recalls = []
    f1s = []

    for value in valid_values:
        # For this value, calculate true positives, false positives, and false negatives
        true_positives = 0
        false_positives = 0
        false_negatives = 0

        for eid in common_ids:
            score1 = scores1[eid]
            score2 = scores2[eid]

            # Skip if either score is None or a special value
            if (
                score1 is None
                or score2 is None
                or str(score1).lower() in special_values
                or str(score2).lower() in special_values
            ):
                continue

            if score2 == value:  # Expert assigned this value
                if score1 == value:
                    true_positives += 1
                else:
                    false_negatives += 1
            elif (
                score1 == value
            ):  # Expert assigned different value but technique assigned this value
                false_positives += 1

        logger.info(
            f"Enum value {value}: TP={true_positives}, FP={false_positives}, FN={false_negatives}"
        )

        # Calculate metrics for this value
        precision, recall, f1 = calculate_precision_recall_f1(
            true_positives, false_positives, false_negatives
        )
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

        logger.info(f"Metrics for value {value}: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}")

    # Calculate macro averages
    macro_precision = sum(precisions) / len(precisions) if precisions else 0.0
    macro_recall = sum(recalls) / len(recalls) if recalls else 0.0
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0

    logger.info(
        f"Final macro-averaged metrics: P={macro_precision:.3f}, R={macro_recall:.3f}, F1={macro_f1:.3f}"
    )

    return macro_precision, macro_recall, macro_f1


def analyze_scores(scores: List[ScoreEntry]) -> Dict:
    """Analyze scores from evaluation results.

    Args:
        scores: List of score entries to analyze

    Returns:
        Dictionary containing analysis results
    """
    # Load metrics configuration
    metrics_config = MetricsConfig.load("metrics_002")  # TODO: Make this configurable

    # Group scores by metric and technique
    metrics_data: Dict[str, List[ScoreEntry]] = defaultdict(list)
    for entry in scores:
        key = f"{entry.metric_id}/{entry.technique_id}"
        metrics_data[key].append(entry)

    results = {}
    for key, entries in metrics_data.items():
        metric_id = key.split("/")[0]
        technique_id = key.split("/")[1]

        # Normalize metric ID by replacing hyphens with underscores
        normalized_metric_id = metric_id.replace("-", "_")

        # Get valid answer types for this metric
        try:
            valid_answer_types = metrics_config.get_metric_answer_types(metric_id)
        except ValueError:
            logger.warning(
                f"Metric {metric_id} not found in configuration, skipping answer type filtering"
            )
            valid_answer_types = ["numerical", "radio_button"]  # Default to all types

        # Filter entries by valid answer types for statistics and agreements
        filtered_entries = [e for e in entries if e.answer_type in valid_answer_types]

        # Get all scores from filtered entries
        score_values = [e.score for e in filtered_entries]

        # Initialize stats
        stats = {
            "count": len(score_values),
            "entries": entries,  # Keep all entries for detailed distribution
            "filtered_entries": filtered_entries,  # Store filtered entries separately
            "agreements": {},  # Will store agreement stats
            "latency": None,  # Will store average latency for LLM techniques
        }

        # Calculate average latency for LLM techniques
        latencies = [e.latency for e in filtered_entries if e.latency is not None]
        if latencies:
            stats["latency"] = sum(latencies) / len(latencies)
        else:
            stats["latency"] = None

        # Calculate agreements if this isn't the expert technique
        if technique_id != "expert/kortemeyer":
            expert_entries = metrics_data[f"{metric_id}/expert/kortemeyer"]
            # Filter expert entries by valid answer types
            filtered_expert_entries = [
                e for e in expert_entries if e.answer_type in valid_answer_types
            ]

            if filtered_expert_entries:
                # Calculate overall agreement using filtered entries
                agreement_pct, total_compared = calculate_agreement(
                    filtered_entries, filtered_expert_entries
                )

                # Calculate precision, recall, and F1 based on metric type
                metric_type = METRIC_TYPE_MAPPING.get(normalized_metric_id)
                logger.info(f"Processing metric {metric_id} with type {metric_type}")

                if metric_type == bool:
                    logger.info(f"Calculating boolean metrics for {metric_id}")
                    precision, recall, f1 = calculate_boolean_metrics(
                        filtered_entries, filtered_expert_entries
                    )
                    logger.info(
                        f"Boolean metrics for {metric_id}: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}"
                    )
                elif metric_type in (BloomLevel, DifficultyLevel, ExerciseRelevance):
                    logger.info(f"Calculating enum metrics for {metric_id}")
                    precision, recall, f1 = calculate_enum_metrics(
                        filtered_entries, filtered_expert_entries
                    )
                    logger.info(
                        f"Enum metrics for {metric_id}: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}"
                    )
                else:
                    logger.warning(f"Unknown metric type for {metric_id}: {metric_type}")
                    precision, recall, f1 = 0.0, 0.0, 0.0

                stats["agreements"]["overall"] = {
                    "percentage": agreement_pct,
                    "total_compared": total_compared,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                }

                # Calculate agreement by answer type (only for valid types)
                answer_types = {e.answer_type for e in filtered_entries}
                stats["agreements"]["by_answer_type"] = {}
                for atype in answer_types:
                    entries_of_type = [e for e in filtered_entries if e.answer_type == atype]
                    expert_entries_of_type = [
                        e for e in filtered_expert_entries if e.answer_type == atype
                    ]
                    if entries_of_type and expert_entries_of_type:
                        agreement_pct, total = calculate_agreement(
                            entries_of_type, expert_entries_of_type
                        )
                        stats["agreements"]["by_answer_type"][atype] = {
                            "percentage": agreement_pct,
                            "total_compared": total,
                        }

                        # Calculate agreement by specific score within this answer type
                        stats["agreements"]["by_answer_type"][atype]["scores"] = {}
                        expert_scores_of_type = {e.score for e in expert_entries_of_type}
                        for score in expert_scores_of_type:
                            entries_of_score = [
                                e
                                for e in entries_of_type
                                if e.exercise_id
                                in {
                                    ex.exercise_id
                                    for ex in expert_entries_of_type
                                    if ex.score == score
                                }
                            ]
                            expert_entries_of_score = [
                                e for e in expert_entries_of_type if e.score == score
                            ]
                            if entries_of_score and expert_entries_of_score:
                                agreement_pct, total = calculate_agreement(
                                    entries_of_score, expert_entries_of_score
                                )
                                stats["agreements"]["by_answer_type"][atype]["scores"][score] = {
                                    "percentage": agreement_pct,
                                    "total_compared": total,
                                }

                # Calculate agreement by date (using filtered entries)
                dates = {e.date for e in filtered_entries if e.date}
                stats["agreements"]["by_date"] = {}
                for date in dates:
                    entries_of_date = [e for e in filtered_entries if e.date == date]
                    expert_entries_of_date = [e for e in filtered_expert_entries if e.date == date]
                    if entries_of_date and expert_entries_of_date:
                        agreement_pct, total = calculate_agreement(
                            entries_of_date, expert_entries_of_date
                        )
                        stats["agreements"]["by_date"][date] = {
                            "percentage": agreement_pct,
                            "total_compared": total,
                        }

                # Calculate agreement by value (using filtered entries)
                stats["agreements"]["by_value"] = {}
                for value in set(score_values):
                    entries_of_value = [e for e in filtered_entries if e.score == value]
                    expert_entries_for_exercises = [
                        e
                        for e in filtered_expert_entries
                        if e.exercise_id in {entry.exercise_id for entry in entries_of_value}
                    ]
                    if entries_of_value and expert_entries_for_exercises:
                        agreement_pct, total = calculate_agreement(
                            entries_of_value, expert_entries_for_exercises
                        )
                        stats["agreements"]["by_value"][value] = {
                            "percentage": agreement_pct,
                            "total_compared": total,
                        }

        # Calculate numeric statistics if possible (using filtered entries)
        numeric_scores = []
        for score in score_values:
            if isinstance(score, (int, float)):
                numeric_scores.append(float(score))
            elif isinstance(score, str):
                try:
                    numeric_scores.append(float(score))
                except ValueError:
                    continue

        if numeric_scores:
            stats.update(
                {
                    "mean": float(np.mean(numeric_scores)),
                    "std": float(np.std(numeric_scores)),
                    "min": float(np.min(numeric_scores)),
                    "max": float(np.max(numeric_scores)),
                }
            )
        else:
            stats.update({"mean": "N/A", "std": "N/A", "min": "N/A", "max": "N/A"})

        results[key] = stats

    return results


def normalize_id(id_str: str) -> str:
    """Normalize an ID string by removing special characters.

    Args:
        id_str: ID string to normalize

    Returns:
        Normalized ID string
    """
    return id_str.replace("/", "_").replace(":", "_")


def save_markdown_report(markdown: str, timestamps: List[str]) -> Path:
    """Save the markdown report to a file.

    Args:
        markdown: The markdown content to save
        timestamps: List of timestamps of the evaluation runs

    Returns:
        Path to the saved markdown file
    """
    output_dir = get_output_dir() / "score_reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create current timestamp for the filename
    current_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_file = output_dir / f"{current_timestamp}_aggregated_scores.md"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(markdown)

    return output_file


def generate_markdown_report(results: Dict, timestamps: List[str], num_examples: int = 3) -> str:
    """Generate a markdown report of the analysis results.

    Args:
        results: Analysis results dictionary
        timestamps: List of timestamps of the evaluation runs included in the analysis
        num_examples: Number of example values to show

    Returns:
        Markdown string containing the report
    """
    metrics: Dict[str, Dict[str, Any]] = {}
    for key, data in results.items():
        metric_id = key.split("/")[0]
        if metric_id not in metrics:
            metrics[metric_id] = {"techniques": {}}
        metrics[metric_id]["techniques"][key] = data

    # Build markdown string
    md = ["# Score Analysis Report\n"]

    # Add included timestamps
    md.append("## Included Evaluation Runs\n")
    for timestamp in sorted(timestamps):
        md.append(f"- `{timestamp}`\n")
    md.append("\n")

    # First create the statistics table (using filtered entries)
    md.append("## Score Statistics by Metric and Technique\n")
    md.append("| Metric/Technique | Count | Mean | Std | Min | Max |")
    md.append("|-----------------|--------|------|-----|-----|-----|")

    # Add table rows
    for key in sorted(results.keys()):
        stats = results[key]
        # Format numeric values with 3 decimal places if they're numbers
        mean = (
            f"{stats['mean']:.3f}"
            if isinstance(stats["mean"], (int, float))
            else str(stats["mean"])
        )
        std = f"{stats['std']:.3f}" if isinstance(stats["std"], (int, float)) else str(stats["std"])
        min_val = (
            f"{stats['min']:.3f}" if isinstance(stats["min"], (int, float)) else str(stats["min"])
        )
        max_val = (
            f"{stats['max']:.3f}" if isinstance(stats["max"], (int, float)) else str(stats["max"])
        )

        md.append(f"| {key} | {stats['count']} | {mean} | {std} | {min_val} | {max_val} |")

    # Then display value distributions grouped by metric_id and technique_id
    md.append("\n## Detailed Score Distribution by Metric and Technique\n")

    # Load metrics configuration to get exercise type info
    metrics_config = MetricsConfig.load("metrics_002")

    for metric_id in sorted(metrics.keys()):
        # Get metric definition to determine exercise types
        metric_def = metrics_config.get_metric(metric_id)
        exercise_types = []
        if metric_def:
            if metric_def.radio_only and not metric_def.numerical_only:
                exercise_types = ["radio_button"]
            elif metric_def.numerical_only and not metric_def.radio_only:
                exercise_types = ["numerical"]
            else:
                exercise_types = ["numerical", "radio_button"]
        exercise_types_str = f" (applies to: {', '.join(exercise_types)})" if exercise_types else ""

        md.append(f"\n### Metric: {metric_id}{exercise_types_str}\n")

        for technique_id in sorted(metrics[metric_id]["techniques"].keys()):
            md.append(f"\n#### Technique: {technique_id}\n")
            stats = metrics[metric_id]["techniques"][technique_id]
            filtered_entries = stats[
                "filtered_entries"
            ]  # Use filtered entries instead of all entries

            # Group entries by score type
            entries_by_type = defaultdict(list)
            for entry in filtered_entries:  # Use filtered entries
                entries_by_type[entry.score_type].append(entry)

            # Display entries for each type
            for score_type, type_entries in sorted(entries_by_type.items()):
                # Group entries by their raw score value (no normalization)
                entries_by_value = defaultdict(list)
                for entry in type_entries:
                    entries_by_value[entry.score].append(entry)

                md.append(f"\n##### {score_type} ({len(type_entries)} total)\n")

                # 1. Overall distribution
                agreements = stats.get("agreements", {})
                overall_agreement = agreements.get("overall", {})
                if overall_agreement:
                    md.append(
                        f"Overall distribution (Agreement with expert/kortemeyer: {overall_agreement['percentage']:.1f}%<br><sub>of {overall_agreement['total_compared']}</sub>):\n"
                    )
                else:
                    md.append("Overall distribution:\n")

                # Group entries by score (using raw scores)
                score_entries_map = defaultdict(list)
                for entry in filtered_entries:  # Use filtered entries
                    if entry.score is not None:
                        score_entries_map[entry.score].append(entry)  # Use raw score directly

                # Print scores and their occurrences
                for score, score_entries in sorted(score_entries_map.items()):
                    num_occurrences = len(score_entries)
                    formatted_score = repr(score)  # Use repr to preserve the exact value

                    # Add agreement percentage if available
                    agreement_str = ""
                    if technique_id != "expert/kortemeyer":
                        value_agreement = (
                            agreements.get("by_value", {}).get(score, {}).get("percentage")
                        )
                        if value_agreement is not None:
                            agreement_str = f" (Agreement: {value_agreement:.1f}%)"

                    examples = [e.exercise_id for e in score_entries[:num_examples]]
                    examples_str = ", ".join(examples) if examples else "none"
                    md.append(
                        f"- {formatted_score}: {num_occurrences} occurrences{agreement_str} (examples: {examples_str})\n"
                    )

                # 2. Distribution by answer type
                md.append("\nDistribution by answer type:\n")
                entries_by_type = defaultdict(list)
                for entry in filtered_entries:  # Use filtered entries
                    if entry.answer_type:
                        entries_by_type[entry.answer_type].append(entry)

                for answer_type in sorted(entries_by_type.keys()):
                    type_entries = entries_by_type[answer_type]
                    num_entries = len(type_entries)

                    # Calculate agreement for this answer type if not expert
                    agreement_str = ""
                    if technique_id != "expert/kortemeyer":
                        type_agreement = (
                            agreements.get("by_answer_type", {})
                            .get(answer_type, {})
                            .get("percentage")
                        )
                        if type_agreement is not None:
                            agreement_str = f" (Agreement: {type_agreement:.1f}%)"

                    md.append(f"\n{answer_type}: {num_entries} entries{agreement_str}\n")

                    # Group entries by score within this answer type (using raw scores)
                    score_entries_map = defaultdict(list)
                    for entry in type_entries:
                        if entry.score is not None:
                            score_entries_map[entry.score].append(entry)  # Use raw score directly

                    # Print scores and their occurrences for this answer type
                    for score, score_entries in sorted(score_entries_map.items()):
                        num_occurrences = len(score_entries)
                        formatted_score = repr(score)  # Use repr to preserve the exact value

                        examples = [e.exercise_id for e in score_entries[:num_examples]]
                        examples_str = ", ".join(examples) if examples else "none"
                        md.append(
                            f"- {formatted_score}: {num_occurrences} occurrences (examples: {examples_str})\n"
                        )

                # 3. Distribution by date
                md.append("\nDistribution by date:\n")
                entries_by_date = defaultdict(list)
                for entry in filtered_entries:  # Use filtered entries
                    if entry.date:
                        entries_by_date[entry.date].append(entry)

                for date in sorted(entries_by_date.keys()):
                    date_entries = entries_by_date[date]
                    num_entries = len(date_entries)

                    # Calculate agreement for this date if not expert
                    agreement_str = ""
                    if technique_id != "expert/kortemeyer":
                        date_agreement = (
                            agreements.get("by_date", {}).get(date, {}).get("percentage")
                        )
                        if date_agreement is not None:
                            agreement_str = f" (Agreement: {date_agreement:.1f}%)"

                    md.append(f"\n{date}: {num_entries} entries{agreement_str}\n")

                    # Group entries by score within this date (using raw scores)
                    score_entries_map = defaultdict(list)
                    for entry in date_entries:
                        if entry.score is not None:
                            score_entries_map[entry.score].append(entry)  # Use raw score directly

                    # Print scores and their occurrences for this date
                    for score, score_entries in sorted(score_entries_map.items()):
                        num_occurrences = len(score_entries)
                        formatted_score = repr(score)  # Use repr to preserve the exact value

                        examples = [e.exercise_id for e in score_entries[:num_examples]]
                        examples_str = ", ".join(examples) if examples else "none"
                        md.append(
                            f"- {formatted_score}: {num_occurrences} occurrences (examples: {examples_str})\n"
                        )

    # After all detailed distributions, show technique rankings by metric
    md.append("\n## Agreement Rankings by Metric\n")

    md.append(
        """Agreement scores are calculated by comparing each technique's evaluations with expert annotations (expert/kortemeyer). The following metrics are calculated:

1. **Overall Agreement**: The percentage of exercises where a technique's score exactly matches the expert's score.
   - Formula: Agreement % = (number of matching scores / total number of compared exercises) × 100
   - For numerical scores: scores match if |score1 - score2| < epsilon (epsilon = 1e-6)
   - For boolean scores: exact match required (True == True, False == False)
   - For ordinal scores (e.g., Bloom levels): exact string match required after normalization

2. **Precision, Recall, and F1 Score**:
   - For boolean metrics:
     - True Positive (TP): Cases where both technique and expert say True
     - False Positive (FP): Cases where technique says True but expert says False
     - False Negative (FN): Cases where technique says False but expert says True
     - Precision = TP / (TP + FP)
     - Recall = TP / (TP + FN)
     - F1 = 2 * (Precision * Recall) / (Precision + Recall)
   - For enum metrics (e.g., Bloom levels):
     - Calculated using macro-averaging
     - For each possible value, calculate precision/recall/F1 treating it as a binary classification
     - Final score is the average across all values
     - Special values like 'not_set', 'nA', 'invalid' are excluded

3. **Agreement by Answer Type**: Separate agreement percentages for each exercise type (numerical/radio_button):
   - Formula for each type: (matches for type / total exercises of that type) × 100
   - Only exercises with valid answer types for the metric are included
   - Example: If a metric only accepts radio_button answers, numerical exercises are filtered out

4. **Agreement by Score Value**: For each expert-assigned score value:
   - Formula: (matches for score S / total exercises where expert gave score S) × 100
   - Calculated separately for each answer type
   - Example: For score value 1: (number of matches where expert gave 1 / total times expert gave 1) × 100

5. **Agreement by Date**: Agreement percentages for each date in student_id:
   - Formula: (matches for date D / total exercises from date D) × 100
   - Uses filtered entries based on valid answer types
   - Helps track consistency or drift over time

Score Matching Rules:
- Boolean values: Direct comparison (True == True, False == False)
- Numerical values: |score1 - score2| < 1e-6
- Ordinal/Enum values: Exact string match after normalization
- String values: Case-sensitive exact match

Notes:
- All percentages are calculated as: (number of matching scores) / (total number of compared exercises) × 100
- 'Samples' column shows the total number of exercises compared
- Average latency is shown for LLM-based techniques (in seconds)
- 'N/A' indicates no data available for that specific comparison
"""
    )

    # Group techniques by metric and sort by agreement percentage
    for metric_id in sorted(metrics.keys()):
        # Get metric definition to determine exercise types
        metric_def = metrics_config.get_metric(metric_id)
        exercise_types = []
        if metric_def:
            if metric_def.radio_only and not metric_def.numerical_only:
                exercise_types = ["radio_button"]
            elif metric_def.numerical_only and not metric_def.radio_only:
                exercise_types = ["numerical"]
            else:
                exercise_types = ["numerical", "radio_button"]
        exercise_types_str = f" (applies to: {', '.join(exercise_types)})" if exercise_types else ""

        md.append(f"\n### Metric: {metric_id}{exercise_types_str}\n")

        # Get expert technique data first to determine valid scores, dates, and answer types
        expert_technique = "expert/kortemeyer"
        expert_key = f"{metric_id}/{expert_technique}"
        expert_stats = metrics[metric_id]["techniques"].get(expert_key)
        if not expert_stats:
            md.append("No expert data available for this metric\n")
            continue

        # Use all entries (not just filtered) to get all possible scores
        expert_entries = expert_stats.get("entries", [])
        expert_dates = {e.date for e in expert_entries if e.date}
        expert_answer_types = {e.answer_type for e in expert_entries if e.answer_type}

        # Collect all unique scores from expert entries
        all_expert_scores = {e.score for e in expert_entries if e.score is not None}

        # Get all techniques for this metric with their agreement stats
        technique_agreements = []

        for technique_id in metrics[metric_id]["techniques"].keys():
            if not technique_id.endswith(expert_technique):
                stats = metrics[metric_id]["techniques"][technique_id]
                if "agreements" in stats:
                    agreements = stats["agreements"]

                    # Get overall agreement
                    overall_agreement = agreements.get("overall", {})
                    overall_pct = overall_agreement.get("percentage", 0.0)
                    total_compared = overall_agreement.get("total_compared", 0)

                    # Get precision, recall, and F1 scores
                    precision = agreements["overall"].get("precision", 0.0)
                    recall = agreements["overall"].get("recall", 0.0)
                    f1 = agreements["overall"].get("f1", 0.0)

                    # Get answer type agreements and specific score agreements
                    answer_type_agreements = {}
                    score_agreements_by_type: Dict[str, Dict[str, Tuple[float, int]]] = {}
                    for atype in expert_answer_types:
                        if atype in agreements.get("by_answer_type", {}):
                            type_data = agreements["by_answer_type"][atype]
                            answer_type_agreements[atype] = type_data["percentage"]
                            # Get score agreements for this type
                            score_agreements_by_type[atype] = {}
                            for score, score_data in type_data.get("scores", {}).items():
                                score_agreements_by_type[atype][score] = score_data["percentage"]

                    # Get date agreements
                    date_agreements = {}
                    for date in expert_dates:
                        if date in agreements.get("by_date", {}):
                            date_agreements[date] = agreements["by_date"][date]["percentage"]

                    # Calculate agreement for each unique score value
                    score_agreements = {}
                    for score in all_expert_scores:
                        # Get filtered entries for this score from both techniques
                        expert_entries_of_score = [
                            e for e in expert_stats.get("filtered_entries", []) if e.score == score
                        ]
                        technique_entries = stats.get("filtered_entries", [])
                        technique_entries_for_exercises = [
                            e
                            for e in technique_entries
                            if e.exercise_id in {ex.exercise_id for ex in expert_entries_of_score}
                        ]

                        if expert_entries_of_score and technique_entries_for_exercises:
                            agreement_pct, total = calculate_agreement(
                                technique_entries_for_exercises, expert_entries_of_score
                            )
                            score_agreements[score] = {
                                "percentage": agreement_pct,
                                "total_compared": total,
                            }

                    technique_agreements.append(
                        {
                            "technique_id": technique_id,
                            "overall_pct": overall_pct,
                            "total_compared": total_compared,
                            "answer_type_agreements": answer_type_agreements,
                            "score_agreements_by_type": score_agreements_by_type,
                            "date_agreements": date_agreements,
                            "score_agreements": score_agreements,
                            "avg_latency": stats.get("latency"),
                            "precision": precision,
                            "recall": recall,
                            "f1": f1,
                        }
                    )

        # Sort by F1 score first, then by overall agreement percentage
        technique_agreements.sort(key=lambda x: (x["f1"], x["overall_pct"]), reverse=True)

        # Create the ranking table
        if technique_agreements:
            # Add table header
            header = [
                "Rank",
                "Technique",
                "Overall %",
                "Precision",
                "Recall",
                "F1",
                "Samples",
                "Avg Latency",
            ]

            # Add answer type columns
            for atype in sorted(expert_answer_types):
                header.append(f"Type {atype}")
                # Add score columns for this type
                expert_scores_of_type = {e.score for e in expert_entries if e.answer_type == atype}
                for score in sorted(expert_scores_of_type):
                    score_str = f"{score:.1f}" if isinstance(score, float) else str(score)
                    header.append(f"{atype} Score {score_str}")

            # Add date columns
            for date in sorted(expert_dates):
                header.append(f"Date {date}")

            # Add columns for all unique scores (independent of answer type)
            for score in sorted(all_expert_scores):
                score_str = f"{score:.1f}" if isinstance(score, float) else str(score)
                header.append(f"Score {score_str}")

            # Create table header
            md.append("| " + " | ".join(header) + " |")
            md.append("|" + "|".join(["-" * len(col) for col in header]) + "|")

            # Add rows
            for rank, agreement in enumerate(technique_agreements, 1):
                row = [
                    str(rank),
                    agreement["technique_id"],
                    f"{agreement['overall_pct']:.1f}%<br><sub>of {agreement['total_compared']}</sub>",
                    f"{agreement['precision']:.3f}",
                    f"{agreement['recall']:.3f}",
                    f"{agreement['f1']:.3f}",
                    str(agreement["total_compared"]),
                    (
                        f"{agreement['avg_latency']:.2f}s"
                        if agreement.get("avg_latency") is not None
                        else "N/A"
                    ),
                ]

                # Add answer type and score agreements
                for atype in sorted(expert_answer_types):
                    # Add overall type agreement
                    type_pct = agreement["answer_type_agreements"].get(atype)
                    type_total = (
                        agreements.get("by_answer_type", {}).get(atype, {}).get("total_compared")
                    )
                    row.append(
                        f"{type_pct:.1f}%<br><sub>of {type_total}</sub>"
                        if type_pct is not None
                        else "N/A"
                    )

                    # Add score agreements for this type
                    expert_scores_of_type = {
                        e.score for e in expert_entries if e.answer_type == atype
                    }
                    for score in sorted(expert_scores_of_type):
                        score_pct = agreement["score_agreements_by_type"].get(atype, {}).get(score)
                        score_total = (
                            agreements.get("by_answer_type", {})
                            .get(atype, {})
                            .get("scores", {})
                            .get(score, {})
                            .get("total_compared")
                        )
                        row.append(
                            f"{score_pct:.1f}%<br><sub>of {score_total}</sub>"
                            if score_pct is not None
                            else "N/A"
                        )

                # Add date agreements
                for date in sorted(expert_dates):
                    pct = agreement["date_agreements"].get(date)
                    date_total = agreements.get("by_date", {}).get(date, {}).get("total_compared")
                    row.append(
                        f"{pct:.1f}%<br><sub>of {date_total}</sub>" if pct is not None else "N/A"
                    )

                # Add agreements for all unique scores
                for score in sorted(all_expert_scores):
                    score_data = agreement["score_agreements"].get(score, {})
                    score_pct = score_data.get("percentage")
                    score_total = score_data.get("total_compared")
                    row.append(
                        f"{score_pct:.1f}%<br><sub>of {score_total}</sub>"
                        if score_pct is not None
                        else "N/A"
                    )

                md.append("| " + " | ".join(row) + " |")
        else:
            md.append("No agreement data available for this metric\n")

    return "\n".join(md)


def generate_html_report(markdown: str, timestamps: List[str]) -> Path:
    """Generate an HTML report from markdown.

    Args:
        markdown: The markdown content to convert
        timestamps: List of timestamps of the evaluation runs

    Returns:
        Path to the generated HTML file
    """
    import markdown2  # type: ignore

    # Convert markdown to HTML with some nice features
    html = markdown2.markdown(
        markdown,
        extras=[
            "tables",
            "header-ids",
            "fenced-code-blocks",
            "break-on-newline",
            "cuddled-lists",
            "code-friendly",
        ],
    )

    # Add CSS for better readability and highlighting
    css = """
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; line-height: 1.6; padding: 1em; max-width: 1200px; margin: 0 auto; }
        table { border-collapse: collapse; width: 100%; margin: 1em 0; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background-color: #f5f5f5; }
        tr:nth-child(even) { background-color: #f9f9f9; }
        h1, h2, h3, h4, h5 { color: #333; margin-top: 1.5em; }
        code { background-color: #f5f5f5; padding: 2px 4px; border-radius: 4px; }

        /* Highlight classes for agreement scores */
        .agreement-high { background-color: #e6ffe6 !important; } /* Light pale green */
        .agreement-low { background-color: #ffe6cc !important; } /* Light pale orange */
    </style>

    <script>
    document.addEventListener('DOMContentLoaded', function() {
        // Process each table in the document
        document.querySelectorAll('table').forEach(function(table) {
            // Get all rows except header
            const rows = Array.from(table.querySelectorAll('tr')).slice(1);
            if (rows.length === 0) return;

            // Process each column starting from index 2 (skipping Rank and Technique columns)
            for (let colIndex = 2; colIndex < rows[0].cells.length; colIndex++) {
                // Extract percentage values from each cell in this column
                const values = rows.map(row => {
                    const cell = row.cells[colIndex];
                    const text = cell.textContent;
                    const match = text.match(/(\\d+\\.?\\d*)%/);
                    return match ? parseFloat(match[1]) : null;
                }).filter(val => val !== null);

                if (values.length < 2) continue;

                // Find min and max values
                const minVal = Math.min(...values);
                const maxVal = Math.max(...values);

                // If difference is more than 15 percentage points, highlight cells
                if (maxVal - minVal > 15) {
                    rows.forEach(row => {
                        const cell = row.cells[colIndex];
                        const text = cell.textContent;
                        const match = text.match(/(\\d+\\.?\\d*)%/);
                        if (match) {
                            const value = parseFloat(match[1]);
                            if (value === maxVal) {
                                cell.classList.add('agreement-high');
                            } else if (value === minVal) {
                                cell.classList.add('agreement-low');
                            }
                        }
                    });
                }
            }
        });
    });
    </script>
    """

    full_html = (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'>{css}</head><body>{html}</body></html>"
    )

    # Save the HTML file
    output_dir = get_output_dir() / "score_reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create current timestamp for the filename
    current_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_file = output_dir / f"{current_timestamp}_aggregated_scores.html"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(full_html)

    return output_file


def main():
    parser = argparse.ArgumentParser(
        description="Analyze evaluation scores from result files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze latest evaluation results
  poetry run analyze-scores 2024-02-21_15-45-05

  # Analyze multiple evaluation runs
  poetry run analyze-scores 2024-02-21_15-45-05 2024-02-22_10-30-00

  # Show more examples per unique value
  poetry run analyze-scores 2024-02-21_15-45-05 --num-examples 5

  # Include human annotations
  poetry run analyze-scores 2024-02-21_15-45-05 --human-annotations data/human/human_annotation_final_sanity.json
""",
    )
    parser.add_argument(
        "timestamps",
        type=str,
        nargs="+",
        help="One or more timestamps of evaluation runs to analyze (YYYY-MM-DD_HH-MM-SS)",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=0,
        help="Number of example files to show for each unique value (default: 0)",
    )
    parser.add_argument(
        "--human-annotations",
        type=str,
        default="data/human/human_annotation_final_sanity.json",
        help="Path to human annotations JSON file to include in analysis",
    )
    args = parser.parse_args()

    all_scores = []

    # Process each run directory
    for timestamp in args.timestamps:
        run_dir = get_run_dir(timestamp)
        if not run_dir.exists():
            logger.error(f"Run directory not found: {run_dir}")
            continue

        # Find all result files in the run directory
        result_files = find_result_files(run_dir)
        if not result_files:
            logger.error(f"No result files found in the run directory: {run_dir}")
            continue

        # Process result files
        scores = process_result_files(result_files, timestamp)
        all_scores.extend(scores)

    # Add human annotations if specified
    if args.human_annotations:
        human_annotations_path = Path(args.human_annotations)
        if not human_annotations_path.exists():
            logger.error(f"Human annotations file not found: {args.human_annotations}")
        else:
            human_scores = load_human_annotations(args.human_annotations)
            all_scores.extend(human_scores)

    if not all_scores:
        logger.error("No scores found in the result files or human annotations")
        return

    # Analyze scores
    results = analyze_scores(all_scores)

    # Generate markdown report
    markdown = generate_markdown_report(results, args.timestamps, args.num_examples)
    md_file = save_markdown_report(markdown, args.timestamps)
    logger.info(f"Markdown report saved to: {md_file}")

    # Generate HTML report
    try:
        import markdown2  # type: ignore

        html_file = generate_html_report(markdown, args.timestamps)
        logger.info(f"HTML report saved to: {html_file}")
    except ImportError:
        logger.warning("To generate HTML reports, install markdown2: poetry add markdown2")


if __name__ == "__main__":
    main()
