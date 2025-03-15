import json

from src.schemas.metric_config_schema import MetricsConfig
from src.utils.paths import (
    get_data_dir,
    get_exercises_by_student_path,
    get_human_annotations_final_path,
)


def augment_exercises(exercises_file, metrics_file, output_file):
    # Load the exercises by student file
    try:
        with open(exercises_file, "r", encoding="utf-8") as f:
            exercises_data = json.load(f)
    except Exception as e:
        print(f"Error loading {exercises_file}: {e}")
        return

    # Load the human annotation metrics file
    try:
        with open(metrics_file, "r", encoding="utf-8") as f:
            annotations_data = json.load(f)
            annotations = annotations_data.get("annotations", {})
    except Exception as e:
        print(f"Error loading {metrics_file}: {e}")
        return

    # Load metrics configuration
    metrics_config = MetricsConfig.load("metrics_002")

    # Get metric sets from the schema
    numerical_keys = sorted(metrics_config.numerical_metrics)
    radio_button_keys = sorted(metrics_config.radio_metrics)

    # Iterate over each student record and then each exercise
    for student_record in exercises_data:
        student_id = student_record.get("student_id")
        if not student_id:
            print("Warning: A student record is missing 'student_id'. Skipping this record.")
            continue

        if "exercises" not in student_record:
            print(f"Warning: Student {student_id} record missing 'exercises' field.")
            continue

        for exercise in student_record["exercises"]:
            exercise_uuid = exercise.get("exercise_uuid")
            if not exercise_uuid:
                print(
                    "Warning: An exercise record is missing 'exercise_uuid'. Skipping this exercise."
                )
                continue

            answer_type = exercise.get("answer_type")
            if not answer_type:
                print(
                    f"Warning: Exercise {exercise_uuid} is missing 'answer_type'. Skipping metrics augmentation for it."
                )
                continue

            # Determine which metric keys are relevant based on the answer type
            if answer_type == "numerical":
                required_keys = numerical_keys
            elif answer_type == "radio_button":
                required_keys = radio_button_keys
            else:
                print(
                    f"Warning: Exercise {exercise_uuid} has unrecognized answer_type '{answer_type}'. Skipping metrics augmentation."
                )
                continue

            # Retrieve the corresponding annotation using the exercise_uuid
            if exercise_uuid not in annotations:
                print(f"Warning: No metrics found for exercise {exercise_uuid}.")
                continue

            annotation = annotations[exercise_uuid]
            if "metrics" not in annotation:
                print(f"Warning: Metrics missing in annotation for exercise {exercise_uuid}.")
                continue

            metrics = annotation["metrics"]
            # Build a dictionary with only the relevant keys
            filtered_metrics = {}
            for key in required_keys:
                if key in metrics:
                    filtered_metrics[key] = metrics[key]
                else:
                    print(f"Warning: Key '{key}' missing in metrics for exercise {exercise_uuid}.")

            # Augment the exercise record with the filtered metrics
            exercise["metrics"] = filtered_metrics

    # Write the augmented data to the output file
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(exercises_data, f, indent=4, ensure_ascii=False)
        print(f"Augmented data has been written to {output_file}.")
    except Exception as e:
        print(f"Error writing to {output_file}: {e}")


def main():
    exercises_file = get_exercises_by_student_path()
    metrics_file = get_human_annotations_final_path()
    output_file = get_data_dir() / "exercises_by_student_metrics.json"
    augment_exercises(exercises_file, metrics_file, output_file)


if __name__ == "__main__":
    main()
