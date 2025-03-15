import sys

sys.setrecursionlimit(10000)

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.schemas.metric_config_schema import MetricsConfig
from src.utils.logger import get_logger
from src.utils.paths import (
    get_data_dir,
    get_dataset_path,
    get_human_annotations_final_path,
    get_single_evals_dir,
)

from .data_loader import load_data

logger = get_logger(__name__)


def load_analysis_data():
    """Load the analysis results JSON file."""
    analysis_file = get_data_dir() / "2025-06-02_21-58-50_analysis.json"
    with open(analysis_file, "r") as f:
        return json.load(f)


def create_dataframe_from_analysis(
    analysis_data, metric_keys, is_boolean=False, exercise_type="all"
):
    """Convert analysis data to DataFrame format compatible with plot_grouped_bar.

    Args:
        analysis_data: The analysis data dictionary
        metric_keys: List of metric keys to include
        is_boolean: Whether to look in boolean_metrics or enum_metrics
        exercise_type: Type of exercises to get stats for ("all", "numerical", "radio")
    """
    rows = []

    # Select the appropriate metrics based on exercise type
    if exercise_type == "numerical":
        metrics_dict = (
            analysis_data["statistics"]["numerical_boolean_metrics"]
            if is_boolean
            else analysis_data["statistics"]["numerical_enum_metrics"]
        )
    elif exercise_type == "radio":
        metrics_dict = (
            analysis_data["statistics"]["radio_boolean_metrics"]
            if is_boolean
            else analysis_data["statistics"]["radio_enum_metrics"]
        )
    else:
        metrics_dict = (
            analysis_data["statistics"]["boolean_metrics"]
            if is_boolean
            else analysis_data["statistics"]["enum_metrics"]
        )

    for metric_key in metric_keys:
        # Convert metric name to use underscores (matching the JSON format)
        metric_key_json = metric_key.replace("-", "_")

        if metric_key_json not in metrics_dict:
            continue

        # Get expert/kortemeyer data
        if "expert/kortemeyer" not in metrics_dict[metric_key_json]:
            continue

        expert_data = metrics_dict[metric_key_json]["expert/kortemeyer"]

        if is_boolean:
            # For boolean metrics, convert to string format "0" and "1"
            rows.append({"Metric": metric_key, "Value": "0", "Count": expert_data["false_count"]})
            rows.append({"Metric": metric_key, "Value": "1", "Count": expert_data["true_count"]})
        else:
            # For enum metrics, use the counts directly
            for value, count in expert_data["counts"].items():
                # Skip not_set and invalid values if they have 0 count
                if value in ["not_set", "invalid"] and count == 0:
                    continue
                rows.append({"Metric": metric_key, "Value": value, "Count": count})

    return pd.DataFrame(rows)


def plot_grouped_bar(df, output_pdf, title, relevant_features, marked_features=None):
    """Plot a grouped bar graph.

    Args:
        df: DataFrame with the data to plot
        output_pdf: Path to save the PDF
        title: Title for the plot
        relevant_features: List of features to include in the plot
        marked_features: Optional set of features to mark with bold font
    """
    # Filter rows to only include the relevant features.
    df = df[df["Metric"].isin(relevant_features)]

    # If DataFrame is empty after filtering, create a minimal DataFrame to avoid errors
    if df.empty:
        logger.warning(f"No data available for {title}. Creating empty plot.")
        df = pd.DataFrame({"Metric": relevant_features, "Value": ["0"], "Count": [0]})

    # Pivot the data: rows are metrics, columns are distinct values, cells are counts.
    pivot_df = df.pivot(index="Metric", columns="Value", values="Count").fillna(0)

    # Reorder the rows according to the order in relevant_features.
    pivot_df = pivot_df.reindex(relevant_features)

    # Attempt to sort the columns numerically.
    try:
        pivot_df.columns = pivot_df.columns.astype(float)
    except:
        pass
    pivot_df = pivot_df.reindex(sorted(pivot_df.columns), axis=1)

    unique_vals = list(pivot_df.columns)

    # Define a color mapping using a fixed colormap so that the same value always gets the same color.
    cmap = plt.get_cmap("tab10")
    colors = {
        val: cmap(i % 10) for i, val in enumerate(unique_vals if unique_vals else [])
    }  # put nan value in the end

    # Create a new figure. Adjust the height based on the number of features.
    fig, ax = plt.subplots(figsize=(12, 0.5 * len(relevant_features) + 2))

    metrics = pivot_df.index.tolist()
    num_metrics = len(metrics)
    num_groups = len(unique_vals)
    # Set the group bar height (each feature's bar group spans 0.8 units on the y-axis)
    bar_height = 0.8 / num_groups
    indices = np.arange(num_metrics)

    # Plot a horizontal bar for each unique value for each metric.
    # Reverse the order of unique_vals to put the first value at the bottom
    for j, val in enumerate(reversed(unique_vals)):
        # Compute the vertical offset for group j.
        # Start from the bottom of the group and move up
        offsets = indices - 0.4 + j * bar_height + bar_height / 2
        counts = pivot_df[val].values
        bars = ax.barh(offsets, counts, height=bar_height, color=colors[val], label=str(val))

        # Add count labels to each bar
        for bar, count in zip(bars, counts):
            if count > 0:  # Only add label if count is greater than 0
                width = bar.get_width()
                # Add a small padding to the right of the bar
                x_pos = width + 0.3
                # Add the count label with improved styling
                ax.text(
                    x_pos,
                    bar.get_y() + bar.get_height() / 2,
                    f"{int(count)}",
                    va="center",
                    ha="left",
                    fontsize=9,  # Slightly smaller font
                    fontweight="bold",  # Make it bold
                    color="#444444",  # Dark gray color
                    bbox=dict(
                        facecolor="white",  # White background
                        alpha=0.7,  # Semi-transparent
                        edgecolor="none",  # No border
                        pad=1,
                    ),
                )  # Small padding around text

    ax.set_yticks(indices)
    ax.set_yticklabels(metrics)

    # Make marked features bold
    if marked_features:
        for label in ax.get_yticklabels():
            if label.get_text() in marked_features:
                label.set_fontweight("bold")

    ax.set_xlabel("Count")
    ax.set_title(title)

    # Create a legend mapping each distinct value to its color.
    # Keep the original order in the legend
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[val]) for val in unique_vals]
    # Position legend outside the plot area
    ax.legend(
        handles,
        [str(val) for val in unique_vals],
        title="Value",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
    )

    # Adjust layout to prevent legend cutoff
    plt.tight_layout()
    # Add extra padding on the right side for the legend
    plt.subplots_adjust(right=0.85)
    plt.savefig(output_pdf, dpi=300, bbox_inches="tight")  # Increased DPI for better quality
    plt.close()
    print(f"Saved grouped bar graph to {output_pdf}")


def main():
    single_evals_dir = get_single_evals_dir()

    # Load metrics configuration
    metrics_config = MetricsConfig.load("metrics_002")

    # Get metric sets from the schema
    numerical_keys = sorted(metrics_config.numerical_metrics, reverse=True)
    radio_button_keys = sorted(metrics_config.radio_metrics, reverse=True)
    mutual_keys = sorted(metrics_config.mutual_metrics, reverse=True)

    # Get numerical-only and radio-only metrics for marking with asterisks
    numerical_only_keys = metrics_config.numerical_only_metrics
    radio_only_keys = metrics_config.radio_only_metrics

    # Load analysis data
    analysis_data = load_analysis_data()

    # Create DataFrames for numerical exercises - check both boolean and enum metrics
    numerical_rows = []
    for metric_key in numerical_keys:
        metric_key_json = metric_key.replace("-", "_")

        # Determine if this is a boolean or categorical metric
        is_boolean = metric_key in metrics_config.bool_metrics

        # Select the appropriate metrics dictionary based on metric type
        if is_boolean:
            metrics_dict = analysis_data["statistics"].get("numerical_boolean_metrics", {})
        else:
            metrics_dict = analysis_data["statistics"].get("numerical_enum_metrics", {})

        if metric_key_json in metrics_dict and "expert/kortemeyer" in metrics_dict[metric_key_json]:
            expert_data = metrics_dict[metric_key_json]["expert/kortemeyer"]

            if is_boolean:
                numerical_rows.append(
                    {"Metric": metric_key, "Value": "0", "Count": expert_data["false_count"]}
                )
                numerical_rows.append(
                    {"Metric": metric_key, "Value": "1", "Count": expert_data["true_count"]}
                )
            else:
                for value, count in expert_data["counts"].items():
                    if value in ["not_set", "invalid"] and count == 0:
                        continue
                    numerical_rows.append({"Metric": metric_key, "Value": value, "Count": count})

    numerical_df = pd.DataFrame(numerical_rows)

    # Create DataFrames for radio exercises - check both boolean and enum metrics
    radio_rows = []
    for metric_key in radio_button_keys:
        metric_key_json = metric_key.replace("-", "_")

        # Determine if this is a boolean or categorical metric
        is_boolean = metric_key in metrics_config.bool_metrics

        # Select the appropriate metrics dictionary based on metric type
        if is_boolean:
            metrics_dict = analysis_data["statistics"].get("radio_boolean_metrics", {})
        else:
            metrics_dict = analysis_data["statistics"].get("radio_enum_metrics", {})

        if metric_key_json in metrics_dict and "expert/kortemeyer" in metrics_dict[metric_key_json]:
            expert_data = metrics_dict[metric_key_json]["expert/kortemeyer"]

            if is_boolean:
                radio_rows.append(
                    {"Metric": metric_key, "Value": "0", "Count": expert_data["false_count"]}
                )
                radio_rows.append(
                    {"Metric": metric_key, "Value": "1", "Count": expert_data["true_count"]}
                )
            else:
                for value, count in expert_data["counts"].items():
                    if value in ["not_set", "invalid"] and count == 0:
                        continue
                    radio_rows.append({"Metric": metric_key, "Value": value, "Count": count})

    radio_df = pd.DataFrame(radio_rows)

    # For mutual metrics, we need to check each one to see if it's boolean or enum
    mutual_rows = []
    for metric_key in mutual_keys:
        metric_key_json = metric_key.replace("-", "_")

        # Determine if this is a boolean or categorical metric
        is_boolean = metric_key in metrics_config.bool_metrics

        # Select the appropriate metrics dictionary based on metric type
        if is_boolean:
            metrics_dict = analysis_data["statistics"].get("boolean_metrics", {})
        else:
            metrics_dict = analysis_data["statistics"].get("enum_metrics", {})

        if metric_key_json in metrics_dict and "expert/kortemeyer" in metrics_dict[metric_key_json]:
            expert_data = metrics_dict[metric_key_json]["expert/kortemeyer"]

            if is_boolean:
                mutual_rows.append(
                    {"Metric": metric_key, "Value": "0", "Count": expert_data["false_count"]}
                )
                mutual_rows.append(
                    {"Metric": metric_key, "Value": "1", "Count": expert_data["true_count"]}
                )
            else:
                for value, count in expert_data["counts"].items():
                    if value in ["not_set", "invalid"] and count == 0:
                        continue
                    mutual_rows.append({"Metric": metric_key, "Value": value, "Count": count})

    mutual_df = pd.DataFrame(mutual_rows)

    # Create a grouped bar graph for numerical exercises.
    plot_grouped_bar(
        numerical_df,
        single_evals_dir / "full_grouped_bar_numerical.pdf",
        "Descriptive statistics for numerical exercises",
        numerical_keys,
        marked_features=numerical_only_keys,
    )

    # Create a grouped bar graph for radio-button exercises.
    plot_grouped_bar(
        radio_df,
        single_evals_dir / "full_grouped_bar_radio.pdf",
        "Descriptive statistics for radio-button exercises",
        radio_button_keys,
        marked_features=radio_only_keys,
    )

    # Create a grouped bar graph for mutual metrics (applies to both types)
    plot_grouped_bar(
        mutual_df,
        single_evals_dir / "full_grouped_bar_mutual.pdf",
        "Descriptive statistics for metrics that apply to both exercise types",
        mutual_keys,
    )


if __name__ == "__main__":
    main()
