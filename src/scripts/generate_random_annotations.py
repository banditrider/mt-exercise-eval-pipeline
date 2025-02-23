"""Script to generate random human annotations for exercises."""

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import click  # type: ignore
from pydantic import BaseModel  # type: ignore

from src.schemas.human_annotations_schema import (
    BloomLevel,
    DifficultyLevel,
    ExerciseAnnotation,
    ExerciseRelevance,
    HumanAnnotations,
    MetricsAnnotation,
)
from src.utils.logger import get_logger
from src.utils.paths import get_dataset_path, get_human_annotations_dir, get_human_annotations_path

logger = get_logger(__name__)


def generate_random_metrics() -> MetricsAnnotation:
    """Generate random metrics for an exercise.

    Returns:
        Random MetricsAnnotation object
    """
    # Generate random boolean values for checkbox metrics
    bool_metrics = {
        "task_is_clear": random.choice([True, False]),
        "task_is_solvable": random.choice([True, False]),
        "contains_misleading_extra_info": random.choice([True, False]),
        "contains_harmless_extra_info": random.choice([True, False]),
        "contains_relatable_extra_info": random.choice([True, False]),
        "uses_standard_notation_concepts": random.choice([True, False]),
        "task_is_specific_and_complete": random.choice([True, False]),
        "asks_for_exactly_one_solution": random.choice([True, False]),
        "asks_for_numerical_answer_only": random.choice([True, False]),
        "measurement_unit_is_clearly_stated": random.choice([True, False]),
        "solution_not_in_problem": random.choice([True, False]),
        "includes_solution_strategy": random.choice([True, False]),
        "realistic_data_used": random.choice([True, False]),
        "grounded_in_textbook": random.choice([True, False]),
        "uniform_option_style": random.choice([True, False]),
        "non_partial_options": random.choice([True, False]),
        "distinct_misconceptions": random.choice([True, False]),
        "single_correct_option": random.choice([True, False]),
        "bias_free_language": random.choice([True, False]),
        "llm_solution_generated": random.choice([True, False]),
        "llm_solution_is_correct": random.choice([True, False]),
    }

    # Generate random enum values for select metrics
    enum_metrics = {
        "bloom_level_of_exercise": random.choice(list(BloomLevel)),
        "expected_bloom_level": random.choice(list(BloomLevel)),
        "exercise_difficulty_level": random.choice(list(DifficultyLevel)),
        "expected_student_difficulty_level": random.choice(list(DifficultyLevel)),
        "exercise_is_relevant_to_user_request": random.choice(list(ExerciseRelevance)),
    }

    # Create and return metrics object
    return MetricsAnnotation(
        **bool_metrics,
        **enum_metrics,
    )


def generate_random_annotations(dataset: List[Dict[str, Any]]) -> HumanAnnotations:
    """Generate random annotations for all exercises in the dataset.

    Args:
        dataset: List of exercises from the dataset

    Returns:
        HumanAnnotations object with random annotations for each exercise
    """
    annotations = {}
    for entry in dataset:
        exercise_id = entry.get("exercise_id") or entry.get(
            "exercise_uuid"
        )  # Will be mapped by alias
        if not exercise_id:
            logger.warning(f"No exercise ID found in entry: {entry}")
            continue

        annotations[exercise_id] = ExerciseAnnotation(
            metrics=generate_random_metrics(),
            quickNotes=random.choice(["", "Some random note", "Another note"]),
            isCompleted=True,
            last_updated=datetime.now(),
        )

    return HumanAnnotations(annotations=annotations)


@click.command()
@click.option(
    "--output-file",
    default="random_human_annotations.json",
    help="Name of the output JSON file (will be saved in data/human/)",
)
def main(output_file: str) -> None:
    """Generate random human annotations for all exercises in the dataset.

    Args:
        output_file: Name of the output JSON file
    """
    try:
        # Load dataset
        from src.schemas.dataset_schema import Dataset

        logger.info("Loading dataset")
        dataset = Dataset.load()

        # Generate random annotations
        logger.info("Generating random annotations")
        annotations = generate_random_annotations([entry.dict() for entry in dataset.entries])

        # Create output directory if it doesn't exist
        human_dir = get_human_annotations_dir()
        human_dir.mkdir(parents=True, exist_ok=True)

        # Get output file path
        output_path = get_human_annotations_path(output_file)

        # Save annotations
        logger.info(f"Saving annotations to {output_path}")
        with open(output_path, "w") as f:
            json.dump(annotations.model_dump(), f, indent=2, default=str)

        # Verify number of entries
        dataset_count = len(dataset)
        annotation_count = len(annotations.annotations)
        logger.info(f"Dataset entries: {dataset_count}")
        logger.info(f"Annotation entries: {annotation_count}")

        if dataset_count != annotation_count:
            logger.error(
                f"Mismatch in number of entries: dataset={dataset_count}, annotations={annotation_count}"
            )
            raise ValueError("Number of annotations does not match dataset")

        logger.info("Successfully generated random annotations")

    except Exception as e:
        logger.error(f"Error generating annotations: {e}")
        raise


if __name__ == "__main__":
    main()
