import sys

sys.setrecursionlimit(10000)

import json
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.schemas.metric_config_schema import MetricsConfig
from src.utils.paths import get_dataset_path, get_human_annotations_final_path, get_single_evals_dir

from .data_loader import load_data


def convert_value(val):
    """
    Convert values to appropriate types for analysis:
    - Booleans -> 0/1
    - Numbers -> as is
    - Numeric strings -> float
    - Categorical strings -> NaN (since we can't use them in correlation)
    - Other types -> NaN
    """
    if isinstance(val, bool):
        return int(val)
    elif isinstance(val, (int, float)):
        return val
    elif isinstance(val, str):
        try:
            return float(val)
        except ValueError:
            # For correlation analysis, we need to skip categorical values
            return np.nan
    else:
        print(f"Warning: Unsupported type {type(val)} for value {val}.")
        return np.nan


def prepare_unified_dataset(dataset, annotations, numerical_keys, radio_button_keys):
    # Compute common features as the intersection of numerical_keys and radio_button_keys.
    common_keys = [key for key in numerical_keys if key in radio_button_keys]
    if not common_keys:
        print("Warning: No common keys found between numerical and radio button metrics.")
        return pd.DataFrame(), []

    unified_data = []
    skipped_count = 0
    categorical_metrics = set()  # Track which metrics contain categorical values

    for entry in dataset:
        # Get exercise ID and check if it's in annotations
        ex_id = str(entry.exercise_id)  # Convert UUID to string for comparison
        if ex_id not in annotations:
            print(f"Warning: No annotation found for exercise {ex_id}. Skipping.")
            skipped_count += 1
            continue

        # Get chosen answer
        chosen = entry.chosen
        if chosen is None:
            print(f"Warning: Exercise {ex_id} is missing 'chosen' field. Skipping.")
            skipped_count += 1
            continue

        # Get answer type from exercise
        answer_type = entry.exercise.answer_type
        if answer_type not in ["numerical", "radio_button"]:
            print(f"Info: Exercise {ex_id} has unrecognized answer_type '{answer_type}'. Skipping.")
            skipped_count += 1
            continue
        # Define problem_type based on answer_type.
        problem_type = "numerical" if answer_type == "numerical" else "radio"

        ann = annotations[ex_id]
        if "metrics" not in ann:
            print(f"Warning: Annotation for exercise {ex_id} is missing 'metrics'. Skipping.")
            skipped_count += 1
            continue

        metrics = ann["metrics"]
        row = {}
        row["chosen"] = int(chosen)
        for key in common_keys:
            if key in metrics:
                val = convert_value(metrics[key])
                row[key] = val
                # Track if this metric contains categorical values
                if isinstance(metrics[key], str) and not isinstance(val, (int, float)):
                    categorical_metrics.add(key)
            else:
                print(f"Warning: Key '{key}' missing in metrics for exercise {ex_id}. Using NaN.")
                row[key] = np.nan
        # Special filter: if llm-solution-generated is False, set llm-solution-is-correct to np.nan
        if (
            "llm-solution-generated" in metrics
            and "llm-solution-is-correct" in row
            and metrics["llm-solution-generated"] is False
        ):
            row["llm-solution-is-correct"] = np.nan
        row["problem_type"] = problem_type
        unified_data.append(row)

    if not unified_data:
        print("Error: No valid data entries found after processing.")
        return pd.DataFrame(), []

    print(
        f"Prepared unified dataset with {len(unified_data)} exercises using {len(common_keys)} common features plus problem_type and chosen indicator."
    )
    if skipped_count > 0:
        print(f"Skipped {skipped_count} exercises due to missing or invalid data.")

    if categorical_metrics:
        print(
            f"Warning: The following metrics contain categorical values and will be excluded from correlation analysis: {sorted(categorical_metrics)}"
        )

    df = pd.DataFrame(unified_data)
    return df, common_keys


def calculate_correlations_with_significance(df, output_base_path, alpha=None):
    """Calculate Spearman correlations with p-values and save to file.

    Args:
        df: DataFrame with features to correlate
        output_base_path: Base path for output file (will be modified based on alpha)
        alpha: Significance level for filtering. If None, all correlations are saved.
    """
    columns = df.columns.tolist()
    n_cols = len(columns)

    # Initialize correlation and p-value matrices
    corr_matrix = pd.DataFrame(index=columns, columns=columns, dtype=float)
    p_matrix = pd.DataFrame(index=columns, columns=columns, dtype=float)

    # Calculate pairwise correlations and p-values
    for i, col1 in enumerate(columns):
        for j, col2 in enumerate(columns):
            if i <= j:  # Only compute upper triangle (correlation matrix is symmetric)
                if col1 == col2:
                    corr_matrix.loc[col1, col2] = 1.0
                    p_matrix.loc[col1, col2] = 0.0
                else:
                    # Get non-null pairs
                    valid_data = df[[col1, col2]].dropna()
                    if len(valid_data) >= 2:
                        corr, p_val = spearmanr(valid_data[col1], valid_data[col2])
                        corr_matrix.loc[col1, col2] = corr
                        p_matrix.loc[col1, col2] = p_val
                    else:
                        corr_matrix.loc[col1, col2] = np.nan
                        p_matrix.loc[col1, col2] = np.nan

                # Fill symmetric position
                if i != j:
                    corr_matrix.loc[col2, col1] = corr_matrix.loc[col1, col2]
                    p_matrix.loc[col2, col1] = p_matrix.loc[col1, col2]

    # Apply significance filtering if alpha is specified
    if alpha is not None:
        # Create a copy for filtered results
        filtered_corr = corr_matrix.copy()

        # Set non-significant correlations to empty string
        for col1 in columns:
            for col2 in columns:
                if col1 != col2:  # Don't filter diagonal (self-correlations)
                    p_val = p_matrix.loc[col1, col2]
                    if pd.isna(p_val) or p_val >= alpha:
                        filtered_corr.loc[col1, col2] = ""
                    else:
                        # Round to 3 decimal places for significant correlations
                        filtered_corr.loc[col1, col2] = round(filtered_corr.loc[col1, col2], 3)

        return filtered_corr
    else:
        # Round all correlations to 3 decimal places
        return corr_matrix.round(3)


def create_feature_correlation_latex_table(output_dir):
    """Create a LaTeX table with correlations and significance markers.

    Reads all correlation CSV files and combines them into a single LaTeX table
    with asterisks indicating significance levels.
    """
    print("\n=== CREATING LATEX TABLE ===")

    # Read all correlation files
    try:
        all_corr = pd.read_csv(
            output_dir / "feature-feature-spearman-correlations.csv", index_col=0
        )
        sig_05 = pd.read_csv(
            output_dir / "feature-feature-spearman-correlations_significant.csv", index_col=0
        )
        sig_01 = pd.read_csv(
            output_dir / "feature-feature-spearman-correlations_very_significant.csv", index_col=0
        )
        sig_001 = pd.read_csv(
            output_dir / "feature-feature-spearman-correlations_highly_significant.csv", index_col=0
        )
    except Exception as e:
        print(f"Error reading correlation files: {e}")
        return

    # Create LaTeX table
    latex_lines = []
    latex_lines.append("\\begin{table}[ht]")
    latex_lines.append("\\centering")
    latex_lines.append(
        "\\caption{Spearman correlations between all features in the dataset. Each cell shows the correlation coefficient between row and column features. Significance levels: * p < 0.05, ** p < 0.01, *** p < 0.001}"
    )
    latex_lines.append("\\label{tab:feature-correlations}")
    latex_lines.append("\\small")  # Make table smaller to fit more columns
    latex_lines.append("\\usepackage{graphicx}")  # Add graphicx package for \rotatebox

    # Determine number of columns
    num_cols = len(all_corr.columns) + 1  # +1 for the metric name column
    col_format = "l|" + "c" * (num_cols - 1)
    latex_lines.append(f"\\begin{{tabular}}{{{col_format}}}")
    latex_lines.append("\\hline")

    # Header row - abbreviate column names if needed
    col_names = []
    for col in all_corr.columns:
        # Abbreviate long column names
        if len(col) > 15:
            parts = col.split("-")
            if len(parts) > 2:
                abbrev = "-".join([p[:3] for p in parts])
            else:
                abbrev = col[:12] + "..."
            col_names.append(f"\\rotatebox{{90}}{{{abbrev}}}")
        else:
            col_names.append(f"\\rotatebox{{90}}{{{col}}}")

    header = "Feature & " + " & ".join(col_names)
    latex_lines.append(header + " \\\\")
    latex_lines.append("\\hline")

    # Process each feature (row)
    for feature in all_corr.index:
        row_values = []

        # Clean up feature name for LaTeX
        feature_clean = feature.replace("_", "\\_").replace("-", "-")
        if len(feature_clean) > 20:
            parts = feature_clean.split("-")
            if len(parts) > 2:
                feature_clean = "-".join([p[:4] for p in parts])
        row_values.append(feature_clean)

        # Process each column
        for col in all_corr.columns:
            # Skip diagonal (self-correlation)
            if feature == col:
                row_values.append("1.00")
                continue

            # Get the correlation value
            corr_val = all_corr.loc[feature, col]

            # Check if it's a valid number
            if pd.isna(corr_val):
                row_values.append("--")
                continue

            # Format the correlation value
            corr_str = f"{corr_val:.2f}"  # Use 3 decimals for space

            # Add significance markers
            if not pd.isna(sig_001.loc[feature, col]) and sig_001.loc[feature, col] != "":
                corr_str = f"\\textbf{{{corr_str}***}}"
            elif not pd.isna(sig_01.loc[feature, col]) and sig_01.loc[feature, col] != "":
                corr_str = f"\\textit{{{corr_str}**}}"
            elif not pd.isna(sig_05.loc[feature, col]) and sig_05.loc[feature, col] != "":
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
    output_file = output_dir / "feature-feature-correlations_table.tex"
    try:
        with open(output_file, "w") as f:
            f.write("\n".join(latex_lines))
        print(f"LaTeX table successfully written to {output_file}")

    except Exception as e:
        print(f"Error writing LaTeX file: {e}")


def main():
    dataset_file = get_dataset_path()
    annotation_file = get_human_annotations_final_path()
    output_file = get_single_evals_dir() / "feature-feature-spearman-correlations.csv"

    # Load metrics configuration
    metrics_config = MetricsConfig.load("metrics_002")

    # Get metric sets from the schema
    numerical_keys = sorted(metrics_config.numerical_metrics)
    radio_button_keys = sorted(metrics_config.radio_metrics)

    dataset, annotations = load_data(dataset_file, annotation_file)
    if dataset is None or annotations is None:
        print("Error loading data. Exiting.")
        return

    df, common_keys = prepare_unified_dataset(
        dataset, annotations, numerical_keys, radio_button_keys
    )

    if df.empty:
        print("Error: No data available for correlation analysis. Exiting.")
        return

    # Validate problem_type column exists and has expected values
    if "problem_type" not in df.columns:
        print("Error: 'problem_type' column missing from dataset. Exiting.")
        return

    expected_types = {"numerical", "radio"}
    actual_types = set(df["problem_type"].unique())
    if not actual_types.issubset(expected_types):
        print(f"Error: Unexpected problem types found: {actual_types - expected_types}. Exiting.")
        return

    # Map the categorical problem_type to a numeric dummy variable: numerical -> 0, radio -> 1.
    df["problem-type-is-radio"] = df["problem_type"].map({"numerical": 0, "radio": 1})
    df = df.drop(columns=["problem_type"])

    # Remove 'expected-bloom-level' and 'expected-student-difficulty-level' columns if present
    dropped_expected = []
    for col in ["expected-bloom-level", "expected-student-difficulty-level"]:
        if col in df.columns:
            df = df.drop(columns=[col])
            dropped_expected.append(col)

    # Print info about dropped expected features
    if dropped_expected:
        print(f"Dropped columns due to excessive missing data: {', '.join(dropped_expected)}")

    # Update the count of features for the output message
    feature_cols = [col for col in df.columns if col not in ["chosen", "problem-type-is-radio"]]
    print(
        f"Prepared unified dataset with {len(df)} exercises using {len(feature_cols)} common features plus problem_type and chosen indicator."
    )

    # Analyze missing values before dropping
    missing_summary = df.isnull().sum()
    total_rows = len(df)
    print("\nSummary of missing values before dropping rows:")
    for col, count in missing_summary.items():
        if count > 0:
            print(f"  - {col}: {count} rows missing ({count/total_rows:.1%})")

    # Drop rows with missing values.
    before = len(df)
    df = df.dropna()
    after = len(df)
    if after < before:
        print(f"Dropped {before - after} rows with missing values.")
    print(f"Remaining rows after dropping: {after}")

    if df.empty:
        print("Error: No data remaining after dropping rows with missing values. Exiting.")
        return

    # Generate all four correlation outputs
    print("\n=== GENERATING CORRELATION OUTPUTS ===")
    output_dir = get_single_evals_dir()

    # 1. All correlations
    print("\n1. Calculating all correlations...")
    all_corr = calculate_correlations_with_significance(df, output_file, alpha=None)
    try:
        all_corr.to_csv(output_file)
        print(f"All correlations saved to {output_file}.")
    except Exception as e:
        print(f"Error writing {output_file}: {e}")

    # 2. Significant correlations (p < 0.05)
    print("\n2. Calculating significant correlations (p < 0.05)...")
    sig_05_file = output_dir / "feature-feature-spearman-correlations_significant.csv"
    sig_05 = calculate_correlations_with_significance(df, sig_05_file, alpha=0.05)
    try:
        sig_05.to_csv(sig_05_file)
        print(f"Significant correlations saved to {sig_05_file}.")
    except Exception as e:
        print(f"Error writing {sig_05_file}: {e}")

    # 3. Very significant correlations (p < 0.01)
    print("\n3. Calculating very significant correlations (p < 0.01)...")
    sig_01_file = output_dir / "feature-feature-spearman-correlations_very_significant.csv"
    sig_01 = calculate_correlations_with_significance(df, sig_01_file, alpha=0.01)
    try:
        sig_01.to_csv(sig_01_file)
        print(f"Very significant correlations saved to {sig_01_file}.")
    except Exception as e:
        print(f"Error writing {sig_01_file}: {e}")

    # 4. Highly significant correlations (p < 0.001)
    print("\n4. Calculating highly significant correlations (p < 0.001)...")
    sig_001_file = output_dir / "feature-feature-spearman-correlations_highly_significant.csv"
    sig_001 = calculate_correlations_with_significance(df, sig_001_file, alpha=0.001)
    try:
        sig_001.to_csv(sig_001_file)
        print(f"Highly significant correlations saved to {sig_001_file}.")
    except Exception as e:
        print(f"Error writing {sig_001_file}: {e}")

    # 5. Create LaTeX table
    print("\n5. Creating LaTeX table with significance markers...")
    create_feature_correlation_latex_table(output_dir)

    print("\n=== ALL CORRELATION CALCULATIONS COMPLETED ===")


if __name__ == "__main__":
    main()
