import csv
import json
from pathlib import Path


def create_metrics_csv():
    # Load the metrics JSON file
    metrics_path = Path("data/metric_versions/metrics_002.json")
    with open(metrics_path, "r") as f:
        data = json.load(f)

    # Define CSV headers - include all fields from the JSON
    headers = [
        "metric_id",
        "human_metric",
        "short_title",
        "category",
        "definition",
        "rating",
        "radio_only",
        "numerical_only",
        "control_type",
        "editable",
        "visible",
        "is_helper_metric",
        "dataset_properties_used",
        "rating_clarifications_and_guidelines",
        "rating_mapping",
        "examples",
        "options",
        "editability_depends_on",
    ]

    # Create CSV file
    output_path = Path("data/metric_versions/metrics_002.csv")
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()

        # Write each metric
        for metric in data["metrics"]:
            # Create a new dict with only the fields we want
            row = {}
            for header in headers:
                value = metric.get(header, "")

                # Handle special cases
                if header == "dataset_properties_used" and isinstance(value, list):
                    value = ", ".join(value)
                elif header == "rating_mapping" and isinstance(value, dict):
                    value = str(value)
                elif header == "options" and isinstance(value, list):
                    value = str(value)

                row[header] = value

            # Write the row
            writer.writerow(row)


if __name__ == "__main__":
    create_metrics_csv()
