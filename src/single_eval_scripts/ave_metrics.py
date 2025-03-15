## TODO: The output of this script is currently not used. When using, explicitly think about how to handle categorical metrics and non-numerical values based on your use case.
import json

from src.utils.paths import get_data_dir, get_exercises_by_student_path, get_single_evals_dir


def calculate_average_metrics(input_file, output_file):
    try:
        with open(input_file, "r", encoding="utf-8") as f:
            students_data = json.load(f)
    except Exception as e:
        print(f"Error loading {input_file}: {e}")
        return

    averaged_results = []

    # Process each student's record
    for student in students_data:
        student_id = student.get("student_id")
        if not student_id:
            print("Warning: A student record is missing 'student_id'. Skipping this record.")
            continue

        exercises = student.get("exercises")
        if not exercises:
            print(f"Warning: Student {student_id} has no 'exercises' list. Skipping.")
            continue

        # Dictionaries to hold cumulative sums and counts per metric
        metric_sums = {}
        metric_counts = {}

        # Iterate over each exercise
        for exercise in exercises:
            exercise_uuid = exercise.get("exercise_uuid", "unknown")
            metrics = exercise.get("metrics")
            if metrics is None:
                print(
                    f"Warning: Exercise {exercise_uuid} for student {student_id} is missing 'metrics'. Skipping this exercise."
                )
                continue

            # Process each metric in this exercise
            for key, value in metrics.items():
                # Convert booleans to integer (True=1, False=0)
                if isinstance(value, bool):
                    numeric_value = int(value)
                # If already numeric (int or float), use as is
                elif isinstance(value, (int, float)):
                    numeric_value = value
                # If the value is a string, try to convert it to a float
                elif isinstance(value, str):
                    try:
                        numeric_value = float(value)
                    except ValueError:
                        print(
                            f"Warning: Metric '{key}' in exercise {exercise_uuid} for student {student_id} has a non-numeric string value: {value}. Skipping this metric."
                        )
                        continue
                else:
                    print(
                        f"Warning: Metric '{key}' in exercise {exercise_uuid} for student {student_id} is of unsupported type {type(value)}. Skipping this metric."
                    )
                    continue

                # Accumulate sums and counts per metric key
                metric_sums[key] = metric_sums.get(key, 0) + numeric_value
                metric_counts[key] = metric_counts.get(key, 0) + 1

        # Compute average for each metric
        averaged_metrics = {}
        for key in metric_sums:
            avg_value = metric_sums[key] / metric_counts[key]
            averaged_metrics[key] = round(avg_value, 2)

        averaged_results.append({"student_id": student_id, "metrics": averaged_metrics})

    # Write the output to the specified file
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(averaged_results, f, indent=4, ensure_ascii=False)
        print(f"Averaged metrics written to {output_file}.")
    except Exception as e:
        print(f"Error writing to {output_file}: {e}")


def main():
    input_file = get_data_dir() / "exercises_by_student_metrics.json"
    output_file = get_single_evals_dir() / "ave_metrics_by_student.json"
    calculate_average_metrics(input_file, output_file)


if __name__ == "__main__":
    main()
