import json
from src.utils.paths import get_dataset_path, get_human_annotations_final_path


def main():
    annotation_file = get_human_annotations_final_path()
    dataset_file = get_dataset_path()

    # Load dataset.json
    try:
        with open(dataset_file, "r", encoding="utf-8") as f:
            dataset = json.load(f)
        print(f"Loaded {len(dataset)} entries from {dataset_file}")
    except Exception as e:
        print(f"Error loading {dataset_file}: {e}")
        return

    # Load human_annotation_final_sanity.json
    try:
        with open(annotation_file, "r", encoding="utf-8") as f:
            annotations_data = json.load(f)
            annotations = annotations_data.get("annotations", {})
        print(f"Loaded annotations for {len(annotations)} exercises from {annotation_file}")
    except Exception as e:
        print(f"Error loading {annotation_file}: {e}")
        return

    # Count exercises with unrealistic data usage
    total_exercises = 0
    unrealistic_data = 0
    unrealistic_data_by_type = {"numerical": 0, "radio_button": 0}
    total_by_type = {"numerical": 0, "radio_button": 0}

    for entry in dataset:
        exercise_uuid = entry.get("exercise_uuid")
        if not exercise_uuid:
            continue

        exercise_type = entry.get("exercise", {}).get("answer_type")
        if not exercise_type:
            continue

        total_exercises += 1
        total_by_type[exercise_type] = total_by_type.get(exercise_type, 0) + 1

        if exercise_uuid in annotations:
            metrics = annotations[exercise_uuid].get("metrics", {})
            if metrics.get("contains-unrealistic-data-usage", False):
                unrealistic_data += 1
                unrealistic_data_by_type[exercise_type] = (
                    unrealistic_data_by_type.get(exercise_type, 0) + 1
                )

    # Print results
    print(f"\nTotal exercises analyzed: {total_exercises}")
    print(
        f"Exercises with unrealistic data usage: {unrealistic_data} ({unrealistic_data/total_exercises*100:.1f}%)"
    )

    print("\nBreakdown by exercise type:")
    for ex_type in total_by_type:
        total = total_by_type[ex_type]
        unrealistic = unrealistic_data_by_type[ex_type]
        if total > 0:
            percentage = unrealistic / total * 100
            print(f"{ex_type}: {unrealistic}/{total} ({percentage:.1f}%)")


if __name__ == "__main__":
    main()
