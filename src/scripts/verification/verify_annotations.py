#!/usr/bin/env python3
"""
This standalone script checks for violations of the aggregated annotations.
We expect that all exercises with is_generated=False have no llm_solution_is_correct evaluation values at this stage.

Note: This is a partial verification script that only checks one specific criterion:
- It verifies that exercises marked as not having a generated solution (is_generated=False)
  do not have any llm_solution_is_correct evaluations.

This script does NOT verify other potential criteria such as:
- Completeness of annotations
- Consistency of other metrics
- Validity of score values
- Presence of required metadata
- etc.

Usage:
    poetry run verify-annotations <path_to_annotations_file>
"""
import json
import sys


def verify_annotations(file_path):
    with open(file_path, "r") as f:
        data = json.load(f)

    violations = []
    counter = 0
    for exercise_id, exercise_data in data["annotations"].items():
        counter += 1
        metrics = exercise_data.get("metrics", {})
        is_generated = (
            metrics.get("llm_solution_generated", {})
            .get("expert/kortemeyer", {})
            .get("score", None)
        )
        is_correct = (
            metrics.get("llm_solution_is_correct", {})
            .get("expert/kortemeyer", {})
            .get("score", None)
        )

        if is_generated is False and is_correct is not None:
            violations.append(
                {"exercise_id": exercise_id, "is_generated": is_generated, "is_correct": is_correct}
            )

    if violations:
        print(f"Found {len(violations)} violations:")
        for v in violations:
            print(
                f"Exercise {v['exercise_id']}: is_generated={v['is_generated']}, is_correct={v['is_correct']}"
            )
    else:
        print(
            "No violations found - all exercises with is_generated=False have no is_correct metric"
        )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: poetry run verify-annotations <path_to_annotations_file>")
        sys.exit(1)

    verify_annotations(sys.argv[1])
