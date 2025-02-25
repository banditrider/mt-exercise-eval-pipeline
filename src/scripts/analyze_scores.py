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
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple, Union

import numpy as np
from rich.console import Console
from rich.table import Table
from tqdm import tqdm

from src.schemas.dataset_schema import Dataset
from src.utils.paths import get_output_dir, get_run_dir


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
                continue

            # Get exercise type from dataset
            exercise_entry = dataset.get_exercise_by_id(exercise_id)
            if not exercise_entry:
                tqdm.write(f"Warning: Exercise {exercise_id} not found in dataset")
                continue

            answer_type = exercise_entry.exercise.answer_type
            date = exercise_entry.student_id.split("_")[0]

            # Get metrics from the MetricsAnnotation object
            metrics = annotation.get("metrics", {})
            if not metrics:
                tqdm.write(f"Warning: No metrics found for exercise {exercise_id}")
                continue

            # Process each metric field from MetricsAnnotation
            for field_name, value in metrics.items():
                if value is None or value == "not_set":
                    continue

                # Skip fields that are internal calculations
                if field_name in ["cognitive_demand_gap", "difficulty_gap"]:
                    continue

                # Determine score type and handle enum values
                if isinstance(value, bool):
                    score_type = "bool"
                elif isinstance(value, (int, float)):
                    score_type = type(value).__name__
                elif isinstance(value, str):
                    if value == "nA":
                        continue  # Skip not applicable scores
                    # Handle enum values (they're strings like "1", "2", etc.)
                    try:
                        float(value)
                        score_type = "str_numeric"
                    except ValueError:
                        score_type = "str"
                else:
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


def normalize_score(score: Any) -> Union[float, str, bool]:
    """Normalize a score value for comparison.

    Converts string numbers to float, keeps other strings as is,
    and preserves booleans.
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


def scores_match(score1: Any, score2: Any, epsilon: float = 1e-6) -> bool:
    """Compare two scores for equality, handling different types appropriately."""
    norm1 = normalize_score(score1)
    norm2 = normalize_score(score2)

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

    # Find common exercise IDs
    common_ids = set(scores1.keys()) & set(scores2.keys())
    if not common_ids:
        return 0.0, 0

    # Count matches
    matches = sum(1 for eid in common_ids if scores_match(scores1[eid], scores2[eid]))
    return (matches / len(common_ids) * 100), len(common_ids)


def analyze_scores(scores: List[ScoreEntry]) -> Dict:
    """Analyze scores from evaluation results.

    Args:
        scores: List of score entries to analyze

    Returns:
        Dictionary containing analysis results
    """
    # Group scores by metric and technique
    metrics_data: Dict[str, List[ScoreEntry]] = defaultdict(list)
    for entry in scores:
        key = f"{entry.metric_id}/{entry.technique_id}"
        metrics_data[key].append(entry)

    results = {}
    for key, entries in metrics_data.items():
        metric_id = key.split("/")[0]
        technique_id = key.split("/")[1]

        # Get all scores
        score_values = [e.score for e in entries]

        # Initialize stats
        stats = {
            "count": len(score_values),
            "entries": entries,
            "agreements": {},  # Will store agreement stats
            "latency": None,  # Will store average latency for LLM techniques
        }

        # Calculate average latency for LLM techniques
        latencies = [e.latency for e in entries if e.latency is not None]
        if latencies:
            stats["latency"] = sum(latencies) / len(latencies)
        else:
            stats["latency"] = None

        # Calculate agreements if this isn't the expert technique
        if technique_id != "expert/kortemeyer":
            expert_entries = metrics_data[f"{metric_id}/expert/kortemeyer"]
            if expert_entries:
                # Calculate overall agreement
                agreement_pct, total_compared = calculate_agreement(entries, expert_entries)
                stats["agreements"]["overall"] = {
                    "percentage": agreement_pct,
                    "total_compared": total_compared,
                }

                # Calculate agreement by answer type
                answer_types = {e.answer_type for e in entries}
                stats["agreements"]["by_answer_type"] = {}
                for atype in answer_types:
                    entries_of_type = [e for e in entries if e.answer_type == atype]
                    expert_entries_of_type = [e for e in expert_entries if e.answer_type == atype]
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

                # Calculate agreement by date
                dates = {e.date for e in entries if e.date}
                stats["agreements"]["by_date"] = {}
                for date in dates:
                    entries_of_date = [e for e in entries if e.date == date]
                    expert_entries_of_date = [e for e in expert_entries if e.date == date]
                    if entries_of_date and expert_entries_of_date:
                        agreement_pct, total = calculate_agreement(
                            entries_of_date, expert_entries_of_date
                        )
                        stats["agreements"]["by_date"][date] = {
                            "percentage": agreement_pct,
                            "total_compared": total,
                        }

                # Calculate agreement by value
                stats["agreements"]["by_value"] = {}
                for value in set(score_values):
                    entries_of_value = [e for e in entries if e.score == value]
                    expert_entries_for_exercises = [
                        e
                        for e in expert_entries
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

        # Calculate numeric statistics if possible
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
    """Normalize an ID by replacing dashes with underscores and converting to lowercase.

    Args:
        id_str: The ID string to normalize

    Returns:
        Normalized ID string
    """
    return id_str.replace("-", "_").lower()


def display_results(results: Dict, console: Console, num_examples: int = 3):
    """Display analysis results in a formatted table.

    Args:
        results: Analysis results dictionary
        console: Rich console for output
        num_examples: Number of example values to show
    """
    metrics: Dict[str, Dict[str, Any]] = {}
    for key, data in results.items():
        metric_id = key.split("/")[0]
        if metric_id not in metrics:
            metrics[metric_id] = {"techniques": {}}
        metrics[metric_id]["techniques"][key] = data

    # First display the statistics table
    table = Table(title="Score Analysis by Metric and Technique")

    table.add_column("Metric/Technique", justify="left", style="cyan")
    table.add_column("Count", justify="right", style="green")
    table.add_column("Mean", justify="right", style="green")
    table.add_column("Std", justify="right", style="green")
    table.add_column("Min", justify="right", style="red")
    table.add_column("Max", justify="right", style="blue")

    # Display table sorted by metric_id/technique_id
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

        table.add_row(key, str(stats["count"]), mean, std, min_val, max_val)

    console.print(table)

    # Then display value distributions grouped by metric_id and technique_id
    console.print("\nDetailed score distribution by metric and technique:")

    for metric_id in sorted(metrics.keys()):
        console.print(f"\n[bold cyan]Metric: {metric_id}[/bold cyan]")

        for technique_id in sorted(metrics[metric_id]["techniques"].keys()):
            console.print(f"[cyan]Technique: {technique_id}[/cyan]")
            stats = metrics[metric_id]["techniques"][technique_id]
            entries = stats["entries"]

            # Group entries by score type
            entries_by_type = defaultdict(list)
            for entry in entries:
                entries_by_type[entry.score_type].append(entry)

            # Display entries for each type
            for score_type, type_entries in sorted(entries_by_type.items()):
                # Group entries by their score value
                entries_by_value = defaultdict(list)
                for entry in type_entries:
                    entries_by_value[entry.score].append(entry)

                console.print(f"\n  [yellow]{score_type}[/yellow] ({len(type_entries)} total):")

                # 1. Overall distribution
                agreements = stats.get("agreements", {})
                overall_agreement = agreements.get("overall", {}).get("percentage", None)
                if overall_agreement is not None:
                    console.print(
                        f"    Overall distribution (Agreement with expert/kortemeyer: {overall_agreement:.1f}%):"
                    )
                else:
                    console.print("    Overall distribution:")

                # Group entries by score
                score_entries_map = defaultdict(list)
                for entry in entries:
                    if entry.score is not None:
                        score_entries_map[str(entry.score)].append(entry)

                # Print scores and their occurrences
                for score, score_entries in sorted(score_entries_map.items()):
                    num_occurrences = len(score_entries)

                    # Format the score based on its type
                    try:
                        score_val = float(score)
                        formatted_score = (
                            f"{score_val:.3f}" if isinstance(score_val, float) else str(score_val)
                        )
                    except ValueError:
                        formatted_score = repr(score)  # Use repr to show string quotes etc.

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
                    console.print(
                        f"      {formatted_score}: {num_occurrences} occurrences{agreement_str} (examples: {examples_str})"
                    )

                # 2. Distribution by answer type
                console.print("\n    Distribution by answer type:")
                entries_by_type = defaultdict(list)
                for entry in entries:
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

                    console.print(f"\n      {answer_type}: {num_entries} entries{agreement_str}")

                    # Group entries by score within this answer type
                    score_entries_map = defaultdict(list)
                    for entry in type_entries:
                        if entry.score is not None:
                            score_entries_map[str(entry.score)].append(entry)

                    # Print scores and their occurrences for this answer type
                    for score, score_entries in sorted(score_entries_map.items()):
                        num_occurrences = len(score_entries)
                        try:
                            score_val = float(score)
                            formatted_score = (
                                f"{score_val:.3f}"
                                if isinstance(score_val, float)
                                else str(score_val)
                            )
                        except ValueError:
                            formatted_score = repr(score)

                        examples = [e.exercise_id for e in score_entries[:num_examples]]
                        examples_str = ", ".join(examples) if examples else "none"
                        console.print(
                            f"        {formatted_score}: {num_occurrences} occurrences (examples: {examples_str})"
                        )

                # 3. Distribution by date
                console.print("\n    Distribution by date:")
                entries_by_date = defaultdict(list)
                for entry in entries:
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

                    console.print(f"\n      {date}: {num_entries} entries{agreement_str}")

                    # Group entries by score within this date
                    score_entries_map = defaultdict(list)
                    for entry in date_entries:
                        if entry.score is not None:
                            score_entries_map[str(entry.score)].append(entry)

                    # Print scores and their occurrences for this date
                    for score, score_entries in sorted(score_entries_map.items()):
                        num_occurrences = len(score_entries)
                        try:
                            score_val = float(score)
                            formatted_score = (
                                f"{score_val:.3f}"
                                if isinstance(score_val, float)
                                else str(score_val)
                            )
                        except ValueError:
                            formatted_score = repr(score)

                        examples = [e.exercise_id for e in score_entries[:num_examples]]
                        examples_str = ", ".join(examples) if examples else "none"
                        console.print(
                            f"        {formatted_score}: {num_occurrences} occurrences (examples: {examples_str})"
                        )

    # After all detailed distributions, show technique rankings by agreement
    console.print("\n[bold cyan]Agreement Rankings by Metric[/bold cyan]")

    # Group techniques by metric and sort by agreement percentage
    for metric_id in sorted(metrics.keys()):
        console.print(f"\n[cyan]Metric: {metric_id}[/cyan]")

        # Get expert technique data first to determine valid scores, dates, and answer types
        expert_technique = "expert/kortemeyer"
        expert_key = f"{metric_id}/{expert_technique}"
        expert_stats = metrics[metric_id]["techniques"].get(expert_key)
        if not expert_stats:
            console.print("  No expert data available for this metric")
            continue

        expert_entries = expert_stats["entries"]
        expert_dates = {e.date for e in expert_entries if e.date}
        expert_answer_types = {e.answer_type for e in expert_entries if e.answer_type}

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

                    technique_agreements.append(
                        {
                            "technique_id": technique_id,
                            "overall_pct": overall_pct,
                            "total_compared": total_compared,
                            "answer_type_agreements": answer_type_agreements,
                            "score_agreements_by_type": score_agreements_by_type,
                            "date_agreements": date_agreements,
                            "avg_latency": stats.get("latency"),
                        }
                    )

        # Sort by overall agreement percentage in descending order
        technique_agreements.sort(key=lambda x: x["overall_pct"], reverse=True)

        # Create and display the ranking table
        if technique_agreements:
            table = Table(
                show_header=True,
                header_style="bold magenta",
                title=f"Agreement Rankings for {metric_id}",
            )

            # Add base columns
            table.add_column("Rank", justify="right", style="dim", width=4)
            table.add_column("Technique", justify="left")
            table.add_column("Overall %", justify="right")
            table.add_column("Samples", justify="right")
            table.add_column("Avg Latency", justify="right")

            # Add answer type columns
            for atype in sorted(expert_answer_types):
                table.add_column(f"Type {atype}", justify="right")
                # Add score columns for this type
                expert_scores_of_type = {e.score for e in expert_entries if e.answer_type == atype}
                for score in sorted(expert_scores_of_type):
                    score_str = f"{score:.1f}" if isinstance(score, float) else str(score)
                    table.add_column(f"{atype} Score {score_str}", justify="right")

            # Add date columns
            for date in sorted(expert_dates):
                table.add_column(f"Date {date}", justify="right")

            # Add rows
            for rank, agreement in enumerate(technique_agreements, 1):
                row = [
                    str(rank),
                    agreement["technique_id"],
                    f"{agreement['overall_pct']:.1f}%",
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
                    row.append(f"{type_pct:.1f}%" if type_pct is not None else "N/A")

                    # Add score agreements for this type
                    expert_scores_of_type = {
                        e.score for e in expert_entries if e.answer_type == atype
                    }
                    for score in sorted(expert_scores_of_type):
                        score_pct = agreement["score_agreements_by_type"].get(atype, {}).get(score)
                        row.append(f"{score_pct:.1f}%" if score_pct is not None else "N/A")

                # Add date agreements
                for date in sorted(expert_dates):
                    pct = agreement["date_agreements"].get(date)
                    row.append(f"{pct:.1f}%" if pct is not None else "N/A")

                table.add_row(*row)

            console.print(table)
        else:
            console.print("  No agreement data available for this metric")


def generate_markdown_report(results: Dict, num_examples: int = 3) -> str:
    """Generate a markdown report of the analysis results.

    Args:
        results: Analysis results dictionary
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

    # First create the statistics table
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

    for metric_id in sorted(metrics.keys()):
        md.append(f"\n### Metric: {metric_id}\n")

        for technique_id in sorted(metrics[metric_id]["techniques"].keys()):
            md.append(f"\n#### Technique: {technique_id}\n")
            stats = metrics[metric_id]["techniques"][technique_id]
            entries = stats["entries"]

            # Group entries by score type
            entries_by_type = defaultdict(list)
            for entry in entries:
                entries_by_type[entry.score_type].append(entry)

            # Display entries for each type
            for score_type, type_entries in sorted(entries_by_type.items()):
                # Group entries by their score value
                entries_by_value = defaultdict(list)
                for entry in type_entries:
                    entries_by_value[entry.score].append(entry)

                md.append(f"\n##### {score_type} ({len(type_entries)} total)\n")

                # 1. Overall distribution
                agreements = stats.get("agreements", {})
                overall_agreement = agreements.get("overall", {}).get("percentage", None)
                if overall_agreement is not None:
                    md.append(
                        f"Overall distribution (Agreement with expert/kortemeyer: {overall_agreement:.1f}%):\n"
                    )
                else:
                    md.append("Overall distribution:\n")

                # Group entries by score
                score_entries_map = defaultdict(list)
                for entry in entries:
                    if entry.score is not None:
                        score_entries_map[str(entry.score)].append(entry)

                # Print scores and their occurrences
                for score, score_entries in sorted(score_entries_map.items()):
                    num_occurrences = len(score_entries)
                    try:
                        score_val = float(score)
                        formatted_score = (
                            f"{score_val:.3f}" if isinstance(score_val, float) else str(score_val)
                        )
                    except ValueError:
                        formatted_score = repr(score)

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
                for entry in entries:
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

                    # Group entries by score within this answer type
                    score_entries_map = defaultdict(list)
                    for entry in type_entries:
                        if entry.score is not None:
                            score_entries_map[str(entry.score)].append(entry)

                    # Print scores and their occurrences for this answer type
                    for score, score_entries in sorted(score_entries_map.items()):
                        num_occurrences = len(score_entries)
                        try:
                            score_val = float(score)
                            formatted_score = (
                                f"{score_val:.3f}"
                                if isinstance(score_val, float)
                                else str(score_val)
                            )
                        except ValueError:
                            formatted_score = repr(score)

                        examples = [e.exercise_id for e in score_entries[:num_examples]]
                        examples_str = ", ".join(examples) if examples else "none"
                        md.append(
                            f"- {formatted_score}: {num_occurrences} occurrences (examples: {examples_str})\n"
                        )

                # 3. Distribution by date
                md.append("\nDistribution by date:\n")
                entries_by_date = defaultdict(list)
                for entry in entries:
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

                    # Group entries by score within this date
                    score_entries_map = defaultdict(list)
                    for entry in date_entries:
                        if entry.score is not None:
                            score_entries_map[str(entry.score)].append(entry)

                    # Print scores and their occurrences for this date
                    for score, score_entries in sorted(score_entries_map.items()):
                        num_occurrences = len(score_entries)
                        try:
                            score_val = float(score)
                            formatted_score = (
                                f"{score_val:.3f}"
                                if isinstance(score_val, float)
                                else str(score_val)
                            )
                        except ValueError:
                            formatted_score = repr(score)

                        examples = [e.exercise_id for e in score_entries[:num_examples]]
                        examples_str = ", ".join(examples) if examples else "none"
                        md.append(
                            f"- {formatted_score}: {num_occurrences} occurrences (examples: {examples_str})\n"
                        )

    # After all detailed distributions, show technique rankings by agreement
    md.append("\n## Agreement Rankings by Metric\n")

    # Group techniques by metric and sort by agreement percentage
    for metric_id in sorted(metrics.keys()):
        md.append(f"\n### Metric: {metric_id}\n")

        # Get expert technique data first to determine valid scores, dates, and answer types
        expert_technique = "expert/kortemeyer"
        expert_key = f"{metric_id}/{expert_technique}"
        expert_stats = metrics[metric_id]["techniques"].get(expert_key)
        if not expert_stats:
            md.append("No expert data available for this metric\n")
            continue

        expert_entries = expert_stats["entries"]
        expert_dates = {e.date for e in expert_entries if e.date}
        expert_answer_types = {e.answer_type for e in expert_entries if e.answer_type}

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

                    technique_agreements.append(
                        {
                            "technique_id": technique_id,
                            "overall_pct": overall_pct,
                            "total_compared": total_compared,
                            "answer_type_agreements": answer_type_agreements,
                            "score_agreements_by_type": score_agreements_by_type,
                            "date_agreements": date_agreements,
                            "avg_latency": stats.get("latency"),
                        }
                    )

        # Sort by overall agreement percentage in descending order
        technique_agreements.sort(key=lambda x: x["overall_pct"], reverse=True)

        # Create the ranking table
        if technique_agreements:
            # Add table header
            header = ["Rank", "Technique", "Overall %", "Samples", "Avg Latency"]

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

            # Create table header
            md.append("| " + " | ".join(header) + " |")
            md.append("|" + "|".join(["-" * len(col) for col in header]) + "|")

            # Add rows
            for rank, agreement in enumerate(technique_agreements, 1):
                row = [
                    str(rank),
                    agreement["technique_id"],
                    f"{agreement['overall_pct']:.1f}%",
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
                    row.append(f"{type_pct:.1f}%" if type_pct is not None else "N/A")

                    # Add score agreements for this type
                    expert_scores_of_type = {
                        e.score for e in expert_entries if e.answer_type == atype
                    }
                    for score in sorted(expert_scores_of_type):
                        score_pct = agreement["score_agreements_by_type"].get(atype, {}).get(score)
                        row.append(f"{score_pct:.1f}%" if score_pct is not None else "N/A")

                # Add date agreements
                for date in sorted(expert_dates):
                    pct = agreement["date_agreements"].get(date)
                    row.append(f"{pct:.1f}%" if pct is not None else "N/A")

                md.append("| " + " | ".join(row) + " |")
        else:
            md.append("No agreement data available for this metric\n")

    return "\n".join(md)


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

    # Create a combined timestamp string for the filename
    combined_timestamp = "_".join(timestamps)
    output_file = output_dir / f"combined_{combined_timestamp}_scores.md"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(markdown)

    return output_file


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

    # Add some basic CSS for better readability
    css = """
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; line-height: 1.6; padding: 1em; max-width: 1200px; margin: 0 auto; }
        table { border-collapse: collapse; width: 100%; margin: 1em 0; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background-color: #f5f5f5; }
        tr:nth-child(even) { background-color: #f9f9f9; }
        h1, h2, h3, h4, h5 { color: #333; margin-top: 1.5em; }
        code { background-color: #f5f5f5; padding: 2px 4px; border-radius: 4px; }
    </style>
    """

    full_html = (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'>{css}</head><body>{html}</body></html>"
    )

    # Save the HTML file
    output_dir = get_output_dir() / "score_reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create a combined timestamp string for the filename
    combined_timestamp = "_".join(timestamps)
    output_file = output_dir / f"combined_{combined_timestamp}_scores.html"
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

  # Include human annotations and generate reports
  poetry run analyze-scores 2024-02-21_15-45-05 --human-annotations data/human/human_annotation_final_sanity.json --markdown --html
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
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Generate a markdown report",
    )
    parser.add_argument(
        "--html",
        action="store_true",
        help="Generate an HTML report (implies --markdown)",
    )
    args = parser.parse_args()

    console = Console()

    all_scores = []

    # Process each run directory
    for timestamp in args.timestamps:
        # Get the run directory using the path utility
        run_dir = get_run_dir(timestamp)
        if not run_dir.exists():
            console.print(f"[red]Run directory not found: {run_dir}[/red]")
            continue

        # Find and process result files
        result_files = find_result_files(run_dir)
        if not result_files:
            console.print(f"[red]No result files found in the run directory: {run_dir}[/red]")
            continue

        # Extract and analyze scores from result files
        scores = process_result_files(result_files, timestamp)
        all_scores.extend(scores)

    # Add human annotations if specified
    if args.human_annotations:
        if not os.path.exists(args.human_annotations):
            console.print(f"[red]Human annotations file not found: {args.human_annotations}[/red]")
            return

        human_scores = load_human_annotations(args.human_annotations)
        all_scores.extend(human_scores)

    if not all_scores:
        console.print("[red]No scores found in the result files or human annotations[/red]")
        return

    # Analyze scores
    results = analyze_scores(all_scores)

    # Always display results to console
    display_results(results, console, args.num_examples)

    # Generate markdown report if requested
    if args.markdown or args.html:
        markdown = generate_markdown_report(results, args.num_examples)
        md_file = save_markdown_report(markdown, args.timestamps)
        console.print(f"\n[green]Markdown report saved to: {md_file}[/green]")

        # Generate HTML if requested
        if args.html:
            try:
                import markdown2  # type: ignore
            except ImportError:
                console.print(
                    "\n[yellow]To generate HTML reports, install markdown2: poetry add markdown2[/yellow]"
                )
                return

            html_file = generate_html_report(markdown, args.timestamps)
            console.print(f"[green]HTML report saved to: {html_file}[/green]")


if __name__ == "__main__":
    main()
