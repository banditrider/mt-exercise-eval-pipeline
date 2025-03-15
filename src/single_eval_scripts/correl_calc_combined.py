import json
from typing import Optional, Tuple

import pandas as pd
from scipy.stats import spearmanr

from src.utils.paths import (
    get_exercises_by_student_metrics_path,
    get_single_evals_dir,
    get_study_exit_survey_path,
)


def load_and_merge_data(
    objective_file: str, survey_file: str
) -> Tuple[pd.DataFrame, list[str], list[str]]:
    """Load objective metrics and survey data, then merge them.

    Returns:
        Tuple of (merged_df, objective_metric_cols, subjective_eval_cols)
    """
    print(f"\n=== DATA LOADING DEBUG INFO ===")
    print(f"Objective file: {objective_file}")
    print(f"Survey file: {survey_file}")

    # Load objective metrics JSON file
    try:
        with open(objective_file, "r", encoding="utf-8") as f:
            objective_data = json.load(f)
        print(f"Successfully loaded {len(objective_data)} records from objective file")
    except Exception as e:
        print(f"Error loading {objective_file}: {e}")
        return pd.DataFrame(), [], []

    # Process and aggregate metrics from exercises
    obj_list = []
    skipped_records = 0
    for i, record in enumerate(objective_data):
        student_id = record.get("student_id")
        if not student_id:
            print(
                f"Warning: Record {i} in the objective file is missing 'student_id'. Skipping this record."
            )
            skipped_records += 1
            continue

        # Aggregate metrics across all exercises for this student
        aggregated_metrics = {}
        exercises = record.get("exercises", [])

        if not exercises:
            print(f"Warning: Student {student_id} has no exercises. Skipping.")
            skipped_records += 1
            continue

        # Count number of exercises for this student
        num_exercises = len(exercises)
        num_chosen = sum(1 for ex in exercises if ex.get("chosen", False))

        # Collect all metrics from all exercises
        all_metrics = {}
        for ex_idx, exercise in enumerate(exercises):
            exercise_metrics = exercise.get("metrics", {})
            for metric_name, metric_value in exercise_metrics.items():
                if metric_name not in all_metrics:
                    all_metrics[metric_name] = []
                all_metrics[metric_name].append(metric_value)

        # Aggregate metrics - using mean for numerical values and mode for categorical
        for metric_name, values in all_metrics.items():
            # Skip if all values are None
            values = [v for v in values if v is not None]
            if not values:
                continue

            # Try to convert to numeric for averaging
            try:
                numeric_values = [float(v) for v in values]
                aggregated_metrics[f"{metric_name}_mean"] = sum(numeric_values) / len(
                    numeric_values
                )
            except (ValueError, TypeError):
                # For non-numeric values, count occurrences
                from collections import Counter

                value_counts = Counter(values)
                most_common = value_counts.most_common(1)[0][0]
                aggregated_metrics[f"{metric_name}_mode"] = most_common

                # Also add proportion of True values for boolean metrics
                if all(isinstance(v, bool) for v in values):
                    true_count = sum(1 for v in values if v)
                    aggregated_metrics[f"{metric_name}_prop_true"] = true_count / len(values)

        # Add summary statistics
        aggregated_metrics["num_exercises"] = num_exercises
        aggregated_metrics["num_chosen"] = num_chosen
        aggregated_metrics["prop_chosen"] = num_chosen / num_exercises if num_exercises > 0 else 0

        # Create record with student_id and aggregated metrics
        flattened = {"student_id": student_id}
        flattened.update(aggregated_metrics)
        obj_list.append(flattened)

    print(
        f"Processed {len(obj_list)} valid records from objective data (skipped {skipped_records})"
    )
    objective_df = pd.DataFrame(obj_list)
    print(f"Objective DataFrame shape: {objective_df.shape}")
    if len(objective_df.columns) <= 10:
        print(f"Objective DataFrame columns: {list(objective_df.columns)}")
    else:
        print(f"Objective DataFrame columns (first 10): {list(objective_df.columns)[:10]}...")
        print(f"Total columns: {len(objective_df.columns)}")
    print(f"Sample student IDs from objective data: {list(objective_df['student_id'].head())}")

    # Load subjective survey CSV file
    try:
        survey_df = pd.read_csv(survey_file, encoding="utf-8")
        print(f"\nSuccessfully loaded survey CSV with shape: {survey_df.shape}")
        print(f"Survey columns: {list(survey_df.columns)}")
    except Exception as e:
        print(f"Error loading {survey_file}: {e}")
        return pd.DataFrame(), [], []

    subjective_cols = [
        "student_id",
        "ChatUseful",
        "ExercisesUseful",
        "QualityAnswers",
        "QualityExplanations",
        "Trustworthiness",
        "Efficiency",
        "Motivation",
        "IndividualNeeds",
    ]

    # Check if all subjective columns exist
    missing_cols = []
    for col in subjective_cols:
        if col not in survey_df.columns:
            print(f"Warning: Column '{col}' not found in {survey_file}.")
            missing_cols.append(col)

    # Only keep columns that exist
    available_cols = [col for col in subjective_cols if col in survey_df.columns]
    print(f"Using {len(available_cols)} available columns from survey: {available_cols}")

    if "student_id" not in available_cols:
        print("ERROR: 'student_id' column not found in survey file!")
        return pd.DataFrame(), [], []

    survey_df = survey_df[available_cols]
    print(f"Survey DataFrame shape after column selection: {survey_df.shape}")
    print(f"Sample student IDs from survey data: {list(survey_df['student_id'].head())}")
    print(f"Survey student_id data type: {survey_df['student_id'].dtype}")
    print(f"Objective student_id data type: {objective_df['student_id'].dtype}")

    # Check for data type mismatches and convert if necessary
    if objective_df["student_id"].dtype != survey_df["student_id"].dtype:
        print("WARNING: student_id data types don't match! Attempting to convert...")
        try:
            # Try to convert both to string for consistency
            objective_df["student_id"] = objective_df["student_id"].astype(str)
            survey_df["student_id"] = survey_df["student_id"].astype(str)
            print("Converted both student_id columns to string type")
        except Exception as e:
            print(f"Error converting student_id types: {e}")

    # Find common student IDs
    obj_students = set(objective_df["student_id"])
    survey_students = set(survey_df["student_id"])
    common_students = obj_students & survey_students
    print(f"\nStudent ID overlap:")
    print(f"  - Unique students in objective data: {len(obj_students)}")
    print(f"  - Unique students in survey data: {len(survey_students)}")
    print(f"  - Common students: {len(common_students)}")
    print(f"  - Students only in objective: {len(obj_students - survey_students)}")
    print(f"  - Students only in survey: {len(survey_students - obj_students)}")

    if len(common_students) == 0:
        print("ERROR: No common student IDs found between the two datasets!")
        print(f"Sample objective student IDs: {list(obj_students)[:5]}")
        print(f"Sample survey student IDs: {list(survey_students)[:5]}")

    # Merge data
    print("\nMerging dataframes...")
    merged_df = pd.merge(objective_df, survey_df, on="student_id", how="inner")
    print(f"Merged DataFrame shape: {merged_df.shape}")

    if merged_df.empty:
        print(
            "ERROR: Merged DataFrame is empty. No matching student_id found between the two files."
        )
        return pd.DataFrame(), [], []

    # Identify columns
    objective_metric_cols = [col for col in objective_df.columns if col != "student_id"]
    subjective_eval_cols = [col for col in survey_df.columns if col != "student_id"]

    print(f"\nIdentified {len(objective_metric_cols)} objective metric columns")
    print(
        f"Identified {len(subjective_eval_cols)} subjective evaluation columns: {subjective_eval_cols}"
    )

    # Check for NaN values
    print("\nChecking for NaN values in merged data:")
    for col in merged_df.columns:
        nan_count = merged_df[col].isna().sum()
        if nan_count > 0:
            print(f"  - {col}: {nan_count} NaN values ({nan_count/len(merged_df)*100:.1f}%)")

    return merged_df, objective_metric_cols, subjective_eval_cols


def calculate_correlations(
    merged_df: pd.DataFrame,
    objective_metric_cols: list[str],
    subjective_eval_cols: list[str],
    output_file: str,
    alpha: Optional[float] = None,
):
    """Calculate Spearman correlations and save to file.

    Args:
        merged_df: Merged dataframe with objective and subjective data
        objective_metric_cols: List of objective metric column names
        subjective_eval_cols: List of subjective evaluation column names
        output_file: Path to save the correlation table
        alpha: Significance level for filtering. If None, all correlations are saved.
    """
    print(f"\n=== CALCULATING CORRELATIONS ===")
    print(f"Output file: {output_file}")
    print(f"Alpha level: {alpha}")
    print(
        f"Computing {len(objective_metric_cols)} x {len(subjective_eval_cols)} = {len(objective_metric_cols) * len(subjective_eval_cols)} correlations"
    )

    # Prepare correlation table
    correlation_table = pd.DataFrame(index=objective_metric_cols, columns=subjective_eval_cols)

    # Track statistics
    total_pairs = 0
    valid_pairs = 0
    significant_pairs = 0
    insufficient_data_pairs = 0

    # Compute correlations
    for obj in objective_metric_cols:
        for subj in subjective_eval_cols:
            total_pairs += 1
            valid = merged_df[[obj, subj]].dropna()

            if len(valid) < 2:
                insufficient_data_pairs += 1
                if alpha is None:
                    correlation_table.loc[obj, subj] = None
                else:
                    correlation_table.loc[obj, subj] = ""
                if insufficient_data_pairs <= 5:  # Only print first few warnings
                    print(
                        f"Warning: Not enough data ({len(valid)} points) for '{obj}' vs '{subj}'."
                    )
            else:
                valid_pairs += 1
                corr, p_value = spearmanr(valid[obj], valid[subj])

                if alpha is None:
                    # Save all correlations
                    correlation_table.loc[obj, subj] = round(corr, 3)
                else:
                    # Only save if significant
                    if p_value < alpha:
                        correlation_table.loc[obj, subj] = round(corr, 3)
                        significant_pairs += 1
                    else:
                        correlation_table.loc[obj, subj] = ""

    # Print statistics
    print(f"\nCorrelation calculation summary:")
    print(f"  - Total pairs: {total_pairs}")
    print(f"  - Valid pairs (sufficient data): {valid_pairs}")
    print(f"  - Insufficient data pairs: {insufficient_data_pairs}")
    if alpha is not None:
        print(f"  - Significant pairs (p < {alpha}): {significant_pairs}")

    # Check if the table is empty
    if alpha is None:
        non_null_count = correlation_table.notna().sum().sum()
        print(f"  - Non-null correlations in table: {non_null_count}")
    else:
        non_empty_count = (correlation_table != "").sum().sum()
        print(f"  - Non-empty correlations in table: {non_empty_count}")

    # Save to CSV
    try:
        correlation_table.to_csv(output_file, index=True)
        print(f"Correlation table successfully written to {output_file}")

        # Verify the file was written
        import os

        if os.path.exists(output_file):
            file_size = os.path.getsize(output_file)
            print(f"  - File size: {file_size} bytes")
            if file_size < 100:
                print("  - WARNING: File seems very small!")
        else:
            print("  - ERROR: File was not created!")

    except Exception as e:
        print(f"Error writing to {output_file}: {e}")


def create_latex_table(output_dir):
    """Create a LaTeX table with correlations and significance markers.

    Reads all correlation CSV files and combines them into a single LaTeX table
    with asterisks indicating significance levels:
    * p < 0.05
    ** p < 0.01
    *** p < 0.001
    """
    print("\n=== CREATING LATEX TABLE ===")

    # Read all correlation files
    try:
        all_corr = pd.read_csv(output_dir / "survey-feature-correlations.csv", index_col=0)
        sig_05 = pd.read_csv(
            output_dir / "survey-feature-correlations_significant.csv", index_col=0
        )
        sig_01 = pd.read_csv(
            output_dir / "survey-feature-correlations_very_significant.csv", index_col=0
        )
        sig_001 = pd.read_csv(
            output_dir / "survey-feature-correlations_highly_significant.csv", index_col=0
        )
    except Exception as e:
        print(f"Error reading correlation files: {e}")
        return

    # Create LaTeX table
    latex_lines = []
    latex_lines.append("\\begin{table}[ht]")
    latex_lines.append("\\centering")
    latex_lines.append(
        "\\caption{Spearman correlations between objective metrics and subjective evaluations. For each student, metrics are aggregated across their exercises: \\_mean represents the average value for numerical metrics, \\_mode indicates the most common value for categorical metrics, and \\_prop shows the proportion of True values for boolean metrics. This aggregation approach allows us to capture both the central tendency (mean/mode) and prevalence (proportion) of different metric types across a student's exercise history. Significance levels: * p < 0.05, ** p < 0.01, *** p < 0.001}"
    )
    latex_lines.append("\\label{tab:correlations}")

    # Determine number of columns
    num_cols = len(all_corr.columns) + 1  # +1 for the metric name column
    col_format = "l" + "c" * (num_cols - 1)
    latex_lines.append(f"\\begin{{tabular}}{{{col_format}}}")
    latex_lines.append("\\hline")

    # Header row
    header = "Metric & " + " & ".join([f"\\rotatebox{{90}}{{{col}}}" for col in all_corr.columns])
    latex_lines.append(header + " \\\\")
    latex_lines.append("\\hline")

    # Process each metric (row)
    for metric in all_corr.index:
        row_values = []

        # Clean up metric name for LaTeX
        metric_clean = metric.replace("_", "\\_")
        row_values.append(metric_clean)

        # Process each subjective evaluation (column)
        for col in all_corr.columns:
            # Get the correlation value
            corr_val = all_corr.loc[metric, col]

            # Check if it's a valid number
            if pd.isna(corr_val):
                row_values.append("--")
                continue

            # Format the correlation value
            corr_str = f"{corr_val:.2f}"

            # Add significance markers with LaTeX formatting
            if not pd.isna(sig_001.loc[metric, col]) and sig_001.loc[metric, col] != "":
                corr_str = f"\\textbf{{{corr_str}***}}"
            elif not pd.isna(sig_01.loc[metric, col]) and sig_01.loc[metric, col] != "":
                corr_str = f"\\textit{{{corr_str}**}}"
            elif not pd.isna(sig_05.loc[metric, col]) and sig_05.loc[metric, col] != "":
                corr_str = f"\\textit{{{corr_str}*}}"

            row_values.append(corr_str)

        # Join the row
        row_str = " & ".join(row_values) + " \\\\"
        latex_lines.append(row_str)

    # Footer
    latex_lines.append("\\hline")
    latex_lines.append("\\end{tabular}")
    latex_lines.append("\\end{table}")

    # Save to file
    output_file = output_dir / "survey-feature-correlations_table.tex"
    try:
        with open(output_file, "w") as f:
            f.write("\n".join(latex_lines))
        print(f"LaTeX table successfully written to {output_file}")

        # Also create a standalone version with preamble
        standalone_file = output_dir / "survey-feature-correlations_table_standalone.tex"
        standalone_lines = (
            [
                "\\documentclass{article}",
                "\\usepackage{booktabs}",
                "\\usepackage{threeparttable}",
                "\\usepackage{graphicx}",
                "\\begin{document}",
                "",
            ]
            + latex_lines
            + ["", "\\end{document}"]
        )

        with open(standalone_file, "w") as f:
            f.write("\n".join(standalone_lines))
        print(f"Standalone LaTeX file written to {standalone_file}")

    except Exception as e:
        print(f"Error writing LaTeX file: {e}")


def main():
    """Main function to generate all four correlation outputs."""
    # Define file paths
    metrics_file = get_exercises_by_student_metrics_path()
    survey_file = get_study_exit_survey_path()
    output_dir = get_single_evals_dir()

    print("=== CORRELATION CALCULATION SCRIPT ===")
    print(f"Metrics file: {metrics_file}")
    print(f"Survey file: {survey_file}")
    print(f"Output directory: {output_dir}")

    # Load and merge data once
    print("\nLoading and merging data...")
    merged_df, objective_cols, subjective_cols = load_and_merge_data(metrics_file, survey_file)

    if merged_df.empty:
        print("\nERROR: Unable to proceed due to empty merged dataframe.")
        return

    print(f"\nSuccessfully loaded and merged data:")
    print(f"  - Merged dataframe shape: {merged_df.shape}")
    print(f"  - Number of objective metrics: {len(objective_cols)}")
    print(f"  - Number of subjective metrics: {len(subjective_cols)}")

    # Generate all four outputs
    print("\n=== GENERATING CORRELATION OUTPUTS ===")

    # 1. All correlations
    print("\n1. Calculating all correlations...")
    calculate_correlations(
        merged_df,
        objective_cols,
        subjective_cols,
        output_dir / "survey-feature-correlations.csv",
        alpha=None,
    )

    # 2. Significant correlations (p < 0.05)
    print("\n2. Calculating significant correlations (p < 0.05)...")
    calculate_correlations(
        merged_df,
        objective_cols,
        subjective_cols,
        output_dir / "survey-feature-correlations_significant.csv",
        alpha=0.05,
    )

    # 3. Very significant correlations (p < 0.01)
    print("\n3. Calculating very significant correlations (p < 0.01)...")
    calculate_correlations(
        merged_df,
        objective_cols,
        subjective_cols,
        output_dir / "survey-feature-correlations_very_significant.csv",
        alpha=0.01,
    )

    # 4. Highly significant correlations (p < 0.001)
    print("\n4. Calculating highly significant correlations (p < 0.001)...")
    calculate_correlations(
        merged_df,
        objective_cols,
        subjective_cols,
        output_dir / "survey-feature-correlations_highly_significant.csv",
        alpha=0.001,
    )

    # 5. Create LaTeX table
    print("\n5. Creating LaTeX table with significance markers...")
    create_latex_table(output_dir)

    print("\n=== ALL CORRELATION CALCULATIONS COMPLETED ===")


if __name__ == "__main__":
    main()
