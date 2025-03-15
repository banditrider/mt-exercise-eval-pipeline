import json

import numpy as np
import pandas as pd

from src.schemas.metric_config_schema import MetricsConfig
from src.utils.paths import get_dataset_path, get_human_annotations_final_path, get_single_evals_dir

from .data_loader import load_data


def main():
    dataset_file = get_dataset_path()
    annotation_file = get_human_annotations_final_path()
    output_file = get_single_evals_dir() / "continuous_metrics.csv"

    # Load metrics configuration
    metrics_config = MetricsConfig.load("metrics_002")

    # Get specific metrics from the schema
    difficulty_metric = "exercise-difficulty-level"
    bloom_metric = "bloom-level-of-exercise"
    expected_difficulty_metric = "expected-student-difficulty-level"
    expected_bloom_metric = "expected-bloom-level"

    # Validate that these metrics exist in the configuration
    for metric in [
        difficulty_metric,
        bloom_metric,
        expected_difficulty_metric,
        expected_bloom_metric,
    ]:
        if metric not in metrics_config.get_available_metrics():
            print(f"Error: Metric {metric} not found in configuration")
            return

    dataset, annotations = load_data(dataset_file, annotation_file)
    if dataset is None or annotations is None:
        print("Error loading data. Exiting.")
        return

    # Extract exercise difficulty and Bloom's taxonomy levels
    exercise_difficulty = []
    bloom_levels = []

    # Extract data for crosstabs
    crosstab_data = []

    for entry in dataset:
        ex_uuid = str(entry.exercise_id)
        if ex_uuid not in annotations:
            continue

        metrics = annotations[ex_uuid].get("metrics", {})

        # Create record for crosstab
        record = {
            "exercise_id": ex_uuid,
            "bloom-level": None,
            "expected-bloom": None,
            "exercise-difficulty": None,
            "expected-student-difficulty": None,
        }

        # Get exercise difficulty
        difficulty = metrics.get(difficulty_metric)
        if difficulty is not None:
            try:
                difficulty = int(difficulty)
                exercise_difficulty.append(difficulty)
                record["exercise-difficulty"] = difficulty
            except ValueError:
                print(f"Warning: Invalid exercise difficulty value for {ex_uuid}: {difficulty}")

        # Get Bloom's taxonomy level
        bloom = metrics.get(bloom_metric)
        if bloom is not None:
            try:
                bloom = int(bloom)
                bloom_levels.append(bloom)
                record["bloom-level"] = bloom
            except ValueError:
                print(f"Warning: Invalid Bloom's taxonomy level for {ex_uuid}: {bloom}")

        # Get expected bloom level
        expected_bloom = metrics.get(expected_bloom_metric)
        if expected_bloom is not None:
            if expected_bloom == "nA":
                record["expected-bloom"] = "nA"
            else:
                try:
                    record["expected-bloom"] = int(expected_bloom)
                except ValueError:
                    print(f"Warning: Invalid expected bloom level for {ex_uuid}: {expected_bloom}")

        # Get expected difficulty level
        expected_difficulty = metrics.get(expected_difficulty_metric)
        if expected_difficulty is not None:
            if expected_difficulty == "nA":
                record["expected-student-difficulty"] = "nA"
            else:
                try:
                    record["expected-student-difficulty"] = int(expected_difficulty)
                except ValueError:
                    print(
                        f"Warning: Invalid expected difficulty for {ex_uuid}: {expected_difficulty}"
                    )

        crosstab_data.append(record)

    # Create DataFrame for crosstab analysis
    df = pd.DataFrame(crosstab_data)

    # Replace None with "nA" for missing values
    df = df.fillna("nA")

    # Create contingency tables
    if exercise_difficulty and bloom_levels:
        # Exercise Difficulty contingency table
        difficulty_counts = pd.Series(exercise_difficulty).value_counts().sort_index()
        difficulty_table = pd.DataFrame(
            {
                "Difficulty Level": difficulty_counts.index,
                "Count": difficulty_counts.values,
                "Percentage": (difficulty_counts.values / len(exercise_difficulty) * 100).round(1),
            }
        )

        # Bloom's Taxonomy contingency table
        bloom_counts = pd.Series(bloom_levels).value_counts().sort_index()
        bloom_table = pd.DataFrame(
            {
                "Bloom Level": bloom_counts.index,
                "Count": bloom_counts.values,
                "Percentage": (bloom_counts.values / len(bloom_levels) * 100).round(1),
            }
        )

        # Save tables to LaTeX format
        single_evals_dir = get_single_evals_dir()

        with open(
            single_evals_dir / "contingency_exercise_difficulty.tex", "w", encoding="utf-8"
        ) as f:
            latex_output = difficulty_table.to_latex(index=False, float_format="%.1f")
            # Add centering
            latex_output = latex_output.replace("\\begin{tabular}", "\\centering\n\\begin{tabular}")
            f.write(latex_output)
            print("Saved exercise difficulty contingency table")

        with open(single_evals_dir / "contingency_bloom.tex", "w", encoding="utf-8") as f:
            latex_output = bloom_table.to_latex(index=False, float_format="%.1f")
            # Add centering
            latex_output = latex_output.replace("\\begin{tabular}", "\\centering\n\\begin{tabular}")
            f.write(latex_output)
            print("Saved Bloom's taxonomy contingency table")
    else:
        print("No valid data found for contingency tables")

    # Create crosstab tables
    # 1. Expected bloom vs actual bloom

    # Convert numeric values to strings for consistent handling
    df["bloom-level-str"] = df["bloom-level"].astype(str)
    df["expected-bloom-str"] = df["expected-bloom"].astype(str)

    bloom_crosstab = pd.crosstab(
        df["bloom-level-str"], df["expected-bloom-str"], margins=True, margins_name="Total"
    )

    # Ensure all expected bloom levels (1-4 and nA) are in columns, even if count is 0
    bloom_col_order = ["1", "2", "3", "4", "nA", "Total"]
    for col in bloom_col_order:
        if col not in bloom_crosstab.columns:
            bloom_crosstab[col] = 0
    bloom_crosstab = bloom_crosstab[bloom_col_order]

    # Ensure all bloom levels (1-4) are in rows
    bloom_row_order = ["1", "2", "3", "4"]
    for row in bloom_row_order:
        if row not in bloom_crosstab.index[:-1]:  # Exclude "Total" row
            bloom_crosstab.loc[row] = 0
    # Reorder rows
    bloom_crosstab = bloom_crosstab.loc[bloom_row_order + ["Total"]]

    # Save bloom crosstab to LaTeX
    with open(
        single_evals_dir / "crosstab_expected_bloom_vs_bloom.tex", "w", encoding="utf-8"
    ) as f:
        latex_output = bloom_crosstab.to_latex()
        # Fix column headers - remove -str suffix and add proper labels
        latex_output = latex_output.replace("expected-bloom-str", "expected-bloom")
        latex_output = latex_output.replace("bloom-level-str", "bloom-level")
        latex_output = latex_output.replace("\\toprule", "\\toprule\nexpected-bloom").replace(
            "{} &", "bloom-level &"
        )
        # Add centering
        latex_output = latex_output.replace("\\begin{tabular}", "\\centering\n\\begin{tabular}")
        f.write(latex_output)
        print("Saved expected bloom vs bloom crosstab table")

    # 2. Expected difficulty vs actual difficulty

    # Convert numeric values to strings for consistent handling
    df["exercise-difficulty-str"] = df["exercise-difficulty"].astype(str)
    df["expected-student-difficulty-str"] = df["expected-student-difficulty"].astype(str)

    difficulty_crosstab = pd.crosstab(
        df["exercise-difficulty-str"],
        df["expected-student-difficulty-str"],
        margins=True,
        margins_name="Total",
    )

    # Ensure all expected difficulty levels (0-4 and nA) are in columns
    difficulty_col_order = ["0", "1", "2", "3", "4", "nA", "Total"]
    for col in difficulty_col_order:
        if col not in difficulty_crosstab.columns:
            difficulty_crosstab[col] = 0
    difficulty_crosstab = difficulty_crosstab[difficulty_col_order]

    # Ensure all difficulty levels (0-4) are in rows
    difficulty_row_order = ["0", "1", "2", "3", "4"]
    for row in difficulty_row_order:
        if row not in difficulty_crosstab.index[:-1]:  # Exclude "Total" row
            difficulty_crosstab.loc[row] = 0
    # Reorder rows
    difficulty_crosstab = difficulty_crosstab.loc[difficulty_row_order + ["Total"]]

    # Save difficulty crosstab to LaTeX
    with open(
        single_evals_dir / "crosstab_expected_difficulty_vs_difficulty.tex", "w", encoding="utf-8"
    ) as f:
        latex_output = difficulty_crosstab.to_latex()
        # Fix column headers - remove -str suffix and add proper labels
        latex_output = latex_output.replace(
            "expected-student-difficulty-str", "expected-student-difficulty"
        )
        latex_output = latex_output.replace("exercise-difficulty-str", "exercise-difficulty")
        latex_output = latex_output.replace(
            "\\toprule", "\\toprule\nexpected-student-difficulty"
        ).replace("{} &", "exercise-difficulty &")
        # Add centering
        latex_output = latex_output.replace("\\begin{tabular}", "\\centering\n\\begin{tabular}")
        f.write(latex_output)
        print("Saved expected difficulty vs difficulty crosstab table")


if __name__ == "__main__":
    main()
