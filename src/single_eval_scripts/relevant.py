import json

import numpy as np

from src.schemas.metric_config_schema import MetricsConfig
from src.utils.paths import get_dataset_path, get_human_annotations_final_path


def main():
    dataset_file = get_dataset_path()
    annotation_file = get_human_annotations_final_path()

    # Load metrics configuration
    metrics_config = MetricsConfig.load("metrics_002")

    # Get the specific metric from the schema
    relevance_metric = "exercise-is-relevant-to-user-request"

    # Validate that this metric exists in the configuration
    if relevance_metric not in metrics_config.get_available_metrics():
        print(f"Error: Metric {relevance_metric} not found in configuration")
        return

    try:
        with open(annotation_file, "r", encoding="utf-8") as f:
            annotations_data = json.load(f)
            annotations = annotations_data.get("annotations", {})
        print(f"Loaded annotations for {len(annotations)} exercises from {annotation_file}")
    except Exception as e:
        print(f"Error loading {annotation_file}: {e}")
        return

    values = []
    for ex_uuid, ann in annotations.items():
        metrics = ann.get("metrics", {})
        # Extract the relevance metric if available
        if relevance_metric in metrics:
            try:
                val = float(metrics[relevance_metric])
                values.append(val)
            except (ValueError, TypeError) as e:
                print(
                    f"Warning: Could not convert value for exercise {ex_uuid}: {metrics[relevance_metric]}"
                )

    if values:
        avg = np.mean(values)
        print(f"Average of '{relevance_metric}': {avg:.3f}")
    else:
        print(f"No values found for '{relevance_metric}'.")


if __name__ == "__main__":
    main()
