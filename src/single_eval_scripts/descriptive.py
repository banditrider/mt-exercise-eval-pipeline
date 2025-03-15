## Obsolete - now using the analysis file created with @statistics.py for @make_graphs.py
import sys

sys.setrecursionlimit(10000)

import json

import numpy as np
import pandas as pd

from src.schemas.metric_config_schema import MetricsConfig
from src.utils.paths import get_dataset_path, get_human_annotations_final_path, get_single_evals_dir

from .data_loader import load_data


def convert_value(val):
    """
    Convert values to appropriate types for analysis:
    - Booleans -> 0/1
    - Numbers -> normalized (integers stay as int, decimals as float)
    - Numeric strings -> normalized (integers as int, decimals as float)
    - Categorical strings -> preserved as strings
    - Other types -> NaN
    """
    if isinstance(val, bool):
        return int(val)
    elif isinstance(val, (int, float)):
        # If float is equivalent to integer, convert to int
        if isinstance(val, float) and val.is_integer():
            return int(val)
        return val
    elif isinstance(val, str):
        try:
            # Try to convert to float first
            float_val = float(val)
            # If it's equivalent to an integer, convert to int
            if float_val.is_integer():
                return int(float_val)
            return float_val
        except ValueError:
            # Preserve categorical string values
            return val
    else:
        print(f"Warning: Unsupported type {type(val)} for value {val}.")
        return np.nan


def prepare_dataset_by_type(dataset, annotations, numerical_keys, radio_button_keys):
    """
    Process the dataset entries. For each exercise:
      - Determine its answer type.
      - For numerical exercises, extract all metrics in numerical_keys.
      - For radio-button exercises, extract all metrics in radio_button_keys.
    Return two DataFrames: one for numerical and one for radio-button exercises.
    """
    num_data = []
    radio_data = []
    for entry in dataset:
        ex_uuid = str(entry.exercise_id)  # Convert UUID to string
        answer_type = entry.exercise.answer_type

        # Look up the metrics from annotations.
        if ex_uuid not in annotations:
            print(f"Warning: No annotation found for exercise {ex_uuid}. Skipping.")
            continue
        ann = annotations[ex_uuid]
        if "metrics" not in ann:
            print(f"Warning: Annotation for exercise {ex_uuid} is missing 'metrics'. Skipping.")
            continue
        metrics = ann["metrics"]

        row = {"exercise_uuid": ex_uuid}
        # Depending on the problem type, extract the corresponding metric keys.
        if answer_type == "numerical":
            for key in numerical_keys:
                if key in metrics:
                    row[key] = convert_value(metrics[key])
                else:
                    row[key] = np.nan
            row["answer_type"] = "numerical"
            num_data.append(row)
        else:  # radio_button
            for key in radio_button_keys:
                if key in metrics:
                    row[key] = convert_value(metrics[key])
                else:
                    row[key] = np.nan
            row["answer_type"] = "radio"
            radio_data.append(row)

    print(f"Prepared {len(num_data)} numerical and {len(radio_data)} radio-button exercises.")
    df_num = pd.DataFrame(num_data)
    df_radio = pd.DataFrame(radio_data)
    return df_num, df_radio


def descriptive_statistics(df, metric_keys, problem_type, output_file):
    """
    For each metric (column) in metric_keys, compute the frequency counts (value counts)
    and output the results as a table with columns: Metric, Value, Count.
    The combined table is saved to the given CSV output file.
    """
    rows = []
    for key in metric_keys:
        if key not in df.columns:
            continue
        counts = df[key].value_counts(dropna=False).reset_index()
        counts.columns = ["Value", "Count"]
        counts["Metric"] = key
        # Order the columns as Metric, Value, Count.
        counts = counts[["Metric", "Value", "Count"]]
        rows.append(counts)

    if rows:
        stats_df = pd.concat(rows, ignore_index=True)
        try:
            stats_df.to_csv(output_file, index=False)
            print(f"Descriptive statistics for {problem_type} exercises saved to {output_file}")
        except Exception as e:
            print(f"Error writing {output_file}: {e}")
    else:
        print(f"No metrics to report for {problem_type} exercises.")


def verify_metric_totals(df, expected_total, metric_type):
    """
    Verify that each metric in the dataframe sums to the expected total.
    Print warnings for any metrics that don't match.
    Returns True if all metrics match the expected total, False otherwise.
    """
    all_correct = True
    for metric in df["Metric"].unique():
        metric_sum = df[df["Metric"] == metric]["Count"].sum()
        if metric_sum != expected_total:
            print(
                f"Warning: Metric '{metric}' in {metric_type} has total {metric_sum}, expected {expected_total}"
            )
            all_correct = False
    return all_correct


def main():
    dataset_file = get_dataset_path()
    annotation_file = get_human_annotations_final_path()

    # Load metrics configuration
    metrics_config = MetricsConfig.load("metrics_002")

    # Get metric sets from the schema
    numerical_keys = sorted(metrics_config.numerical_metrics)
    radio_button_keys = sorted(metrics_config.radio_metrics)

    dataset, annotations = load_data(dataset_file, annotation_file)
    if dataset is None or annotations is None:
        print("Error loading data. Exiting.")
        return

    # Prepare separate DataFrames for numerical and radio-button exercises.
    df_num, df_radio = prepare_dataset_by_type(
        dataset, annotations, numerical_keys, radio_button_keys
    )

    # For descriptive purposes, report counts of exercises by problem type.
    print("Overall counts:")
    print(f"Numerical exercises: {len(df_num)}")
    print(f"Radio-button exercises: {len(df_radio)}")

    # Generate frequency tables (descriptive statistics) for each set of metrics.
    descriptive_statistics(
        df_num, numerical_keys, "numerical", get_single_evals_dir() / "descriptive_numerical.csv"
    )
    descriptive_statistics(
        df_radio,
        radio_button_keys,
        "radio-button",
        get_single_evals_dir() / "descriptive_radio.csv",
    )

    mutual_keys = sorted(metrics_config.mutual_metrics)

    df_all = pd.concat([df_num, df_radio], ignore_index=True)

    descriptive_statistics(
        df_all,
        mutual_keys,
        "all (mutual metrics)",
        get_single_evals_dir() / "descriptive_mutual.csv",
    )

    # Verify totals for each metric type
    print("\nVerifying metric totals:")
    numerical_ok = verify_metric_totals(
        pd.read_csv(get_single_evals_dir() / "descriptive_numerical.csv"), 263, "numerical"
    )
    radio_ok = verify_metric_totals(
        pd.read_csv(get_single_evals_dir() / "descriptive_radio.csv"), 280, "radio-button"
    )
    mutual_ok = verify_metric_totals(
        pd.read_csv(get_single_evals_dir() / "descriptive_mutual.csv"), 543, "mutual"
    )

    if numerical_ok and radio_ok and mutual_ok:
        print("\nAll metric totals are correct:")
        print("- Numerical metrics: 263")
        print("- Radio-button metrics: 280")
        print("- Mutual metrics: 543")


if __name__ == "__main__":
    main()
