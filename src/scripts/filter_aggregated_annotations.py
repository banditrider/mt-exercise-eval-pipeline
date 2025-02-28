#!/usr/bin/env python3
"""
Script to filter aggregated annotations by removing llm_solution_is_correct entries
where ai_solution_generated is false.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.utils.logger import get_logger
from src.utils.paths import get_output_dir

logger = get_logger(__name__)


def load_aggregated_annotations(file_path: Path) -> Dict[str, Any]:
    """Load aggregated annotations from file.

    Args:
        file_path: Path to the aggregated annotations file

    Returns:
        The loaded annotations as a dictionary
    """
    logger.info(f"Loading aggregated annotations from {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def filter_annotations(annotations: Dict[str, Any]) -> Tuple[Dict[str, Any], int, Dict[str, int]]:
    """Filter out llm_solution_is_correct entries with ai_solution_generated=false.

    Args:
        annotations: The aggregated annotations dictionary

    Returns:
        Tuple containing:
        - The filtered annotations dictionary
        - The total number of entries removed
        - Dictionary with count per metric format
    """
    removed_count = 0
    format_counts = {"llm_solution_is_correct": 0, "llm-solution-is-correct": 0}
    llm_metric_keys = ["llm_solution_is_correct", "llm-solution-is-correct"]

    # Deep copy the annotations to avoid modifying the original while iterating
    filtered_annotations = annotations.copy()

    # Get the annotations object
    exercise_annotations = filtered_annotations.get("annotations", {})

    # Track which entries to remove
    entries_to_remove = []

    # Iterate through all exercise annotations
    for exercise_id, exercise_data in exercise_annotations.items():
        metrics = exercise_data.get("metrics", {})

        # Check both possible keys for llm_solution_is_correct
        for metric_key in llm_metric_keys:
            if metric_key in metrics:
                # Check each technique for this metric
                technique_entries = metrics[metric_key]
                for technique_id, technique_data in list(technique_entries.items()):
                    # Check if ai_solution_generated is false in metadata
                    metadata = technique_data.get("metadata", {})
                    ai_solution_generated = metadata.get("ai_solution_generated", "True")

                    # Convert string representation to boolean
                    is_solution_generated = ai_solution_generated.lower() not in ("false", "0", "")

                    if not is_solution_generated:
                        # Store info about the entry to remove
                        entries_to_remove.append(
                            {
                                "exercise_id": exercise_id,
                                "metric_id": metric_key,
                                "technique_id": technique_id,
                            }
                        )
                        # Remove the entry
                        technique_entries.pop(technique_id)
                        removed_count += 1
                        format_counts[metric_key] += 1

    # If we have a discarded_annotations section, add these entries to it
    if "discarded_annotations" not in filtered_annotations:
        filtered_annotations["discarded_annotations"] = {
            "no_solution_generated": [],
            "answer_type_not_matching": [],
        }

    # Add entry keys to the no_solution_generated list
    for entry in entries_to_remove:
        key = f"{entry['exercise_id']}/{entry['metric_id']}/{entry['technique_id']}"
        filtered_annotations["discarded_annotations"]["no_solution_generated"].append(key)

    return filtered_annotations, removed_count, format_counts


def save_filtered_annotations(annotations: Dict[str, Any], input_path: Path) -> Path:
    """Save filtered annotations to a new file.

    Args:
        annotations: The filtered annotations dictionary
        input_path: Original input file path to derive the output filename

    Returns:
        Path to the saved file
    """
    # Create output filename by adding _filtered to the original name
    stem = input_path.stem
    if "_aggregated_annotations" in stem:
        new_stem = stem.replace("_aggregated_annotations", "_filtered_aggregated_annotations")
    else:
        new_stem = f"{stem}_filtered"

    output_path = input_path.parent / f"{new_stem}.json"

    logger.info(f"Saving filtered annotations to {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, indent=2)

    return output_path


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Filter aggregated annotations to remove invalid entries."
    )
    parser.add_argument(
        "--input",
        type=str,
        help="Input aggregated annotations file. If not specified, will use the most recent file in output/aggregated_annotations.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for filtered file. If not specified, will use the same directory as the input file.",
    )

    args = parser.parse_args()

    # Get input file path
    if args.input:
        input_path = Path(args.input)
    else:
        # Find most recent aggregated annotations file
        aggregated_dir = get_output_dir() / "aggregated_annotations"
        if not aggregated_dir.exists():
            logger.error(f"Aggregated annotations directory not found: {aggregated_dir}")
            return

        files = list(aggregated_dir.glob("*_aggregated_annotations.json"))
        if not files:
            logger.error(f"No aggregated annotations files found in {aggregated_dir}")
            return

        # Sort by modification time (most recent first)
        files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        input_path = files[0]
        logger.info(f"Using most recent aggregated annotations file: {input_path}")

    # Check if input file exists
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        return

    # Load the annotations
    annotations = load_aggregated_annotations(input_path)

    # Filter the annotations
    filtered_annotations, removed_count, format_counts = filter_annotations(annotations)

    # Log the results with details for each format
    logger.info(f"Removed {removed_count} total entries with ai_solution_generated=false")
    logger.info(
        f"  - Format 'llm_solution_is_correct': {format_counts['llm_solution_is_correct']} entries removed"
    )
    logger.info(
        f"  - Format 'llm-solution-is-correct': {format_counts['llm-solution-is-correct']} entries removed"
    )

    # Save the filtered annotations
    output_path = save_filtered_annotations(filtered_annotations, input_path)
    logger.info(f"Saved filtered annotations to {output_path}")


if __name__ == "__main__":
    main()
