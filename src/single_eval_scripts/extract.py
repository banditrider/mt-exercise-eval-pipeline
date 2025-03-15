import json

from src.utils.paths import get_data_dir, get_dataset_path


def process_dataset(filename):
    with open(filename, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            print(f"Error decoding JSON: {e}")
            return

    # Dictionary to group exercises by student_id
    grouped = {}

    for entry in data:
        # Only process entries that have an "exercise_uuid"
        if "exercise_uuid" not in entry:
            continue

        student_id = entry.get("student_id")
        if student_id is None:
            print("Warning: A record is missing 'student_id'. Skipping this record.")
            continue

        # Check required keys and warn if any are missing
        if "chosen" not in entry:
            print(
                f"Warning: Record with exercise_uuid {entry.get('exercise_uuid')} is missing 'chosen' field."
            )
            continue

        exercise_info = entry.get("exercise")
        if not exercise_info:
            print(
                f"Warning: Record with exercise_uuid {entry.get('exercise_uuid')} is missing 'exercise' field."
            )
            continue

        answer_type = exercise_info.get("answer_type")
        if answer_type is None:
            print(
                f"Warning: Record with exercise_uuid {entry.get('exercise_uuid')} is missing 'answer_type' in 'exercise'."
            )
            continue

        # Create the exercise object
        exercise_obj = {
            "exercise_uuid": entry["exercise_uuid"],
            "chosen": entry["chosen"],
            "answer_type": answer_type,
        }

        # Group by student_id
        if student_id not in grouped:
            grouped[student_id] = {"student_id": student_id, "exercises": []}
        grouped[student_id]["exercises"].append(exercise_obj)

    # Convert the grouped dictionary into a list
    result = list(grouped.values())

    return result


def main():
    # Use paths.py utility to get dataset path
    dataset_path = get_dataset_path()
    result = process_dataset(dataset_path)

    if result is not None:
        # Create output path using paths.py utility
        output_path = get_data_dir() / "exercises_by_student.json"

        # Save the result to a JSON file
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4, ensure_ascii=False)
        print(f"Successfully saved grouped exercises to {output_path}")


if __name__ == "__main__":
    main()
