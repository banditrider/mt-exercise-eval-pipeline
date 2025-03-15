"""Module for loading dataset and annotations in single evaluation scripts."""

from src.schemas.dataset_schema import Dataset
from src.utils.score_entries import load_human_annotations


def load_data(dataset_file, annotation_file):
    """Load dataset and annotations using proper schemas.

    Args:
        dataset_file: Path to the dataset file
        annotation_file: Path to the annotations file

    Returns:
        Tuple of (dataset entries, annotations) or (None, None) if loading fails
    """
    # Load the exercises using the Dataset schema
    try:
        dataset = Dataset.load()
        print(f"Loaded {len(dataset)} exercises from {dataset_file}")
    except Exception as e:
        print(f"Error loading {dataset_file}: {e}")
        return None, None

    # Load the annotations using the proper loader
    try:
        score_entries = load_human_annotations(annotation_file)
        # Convert score entries to the format we need
        annotations = {}
        removed_correct_count = 0

        # First pass: collect all llm-solution-generated values
        generated_values = {}
        for entry in score_entries:
            if entry.metric_id == "llm-solution-generated":
                generated_values[entry.exercise_id] = entry.raw_score

        # Second pass: process all entries
        for entry in score_entries:
            if entry.exercise_id not in annotations:
                annotations[entry.exercise_id] = {"metrics": {}}

            # Special handling for llm-solution-is-correct
            if entry.metric_id == "llm-solution-is-correct":
                # Check if llm-solution-generated exists and is False
                if (
                    entry.exercise_id in generated_values
                    and not generated_values[entry.exercise_id]
                ):
                    removed_correct_count += 1
                    continue  # Skip adding this metric

            annotations[entry.exercise_id]["metrics"][entry.metric_id] = entry.raw_score

        print(f"Loaded annotations for {len(annotations)} exercises from {annotation_file}")
        print(
            f"Removed {removed_correct_count} llm-solution-is-correct entries where llm-solution-generated was false"
        )
    except Exception as e:
        print(f"Error loading {annotation_file}: {e}")
        return None, None

    return dataset.entries, annotations
