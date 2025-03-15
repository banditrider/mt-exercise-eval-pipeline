import json
import re
from pathlib import Path

import numpy as np

from src.schemas.metric_config_schema import MetricsConfig
from src.utils.logger import get_logger
from src.utils.paths import get_data_dir, get_single_evals_dir

logger = get_logger(__name__)


def get_class_labels(metric_name, metrics_config, statistics_data=None):
    """Get the class labels for a metric."""
    # For boolean metrics
    metric = next((m for m in metrics_config.metrics if m.metric_id == metric_name), None)

    if metric and metric.control_type == "checkbox":
        return ["False", "True"]

    # For enum metrics, extract from statistics data if available
    if statistics_data:
        # Get any technique's data to extract the class labels
        for technique_data in statistics_data.values():
            if "counts" in technique_data:
                # Get all keys
                all_keys = set(technique_data["counts"].keys())
                special_keys = {"not_set", "invalid"}

                # Separate numerical keys, nA, and other special keys
                numerical_keys = sorted(
                    [k for k in all_keys if k not in special_keys and k != "nA" and k.isdigit()]
                )

                # Build final order: numerical keys, then nA, then other special keys
                final_keys = numerical_keys
                if "nA" in all_keys:
                    final_keys.append("nA")
                # Add other special keys in sorted order
                other_special = sorted([k for k in special_keys if k in all_keys])
                final_keys.extend(other_special)

                return final_keys
            break

    # Fallback to predefined labels
    if metric_name == "bloom-level-of-exercise":
        return ["1", "2", "3", "4"]
    elif metric_name == "expected-bloom-level":
        return ["1", "2", "3", "4", "nA"]
    elif metric_name == "exercise-difficulty-level":
        return ["0", "1", "2", "3", "4"]
    elif metric_name == "expected-student-difficulty-level":
        return ["0", "1", "2", "3", "4", "nA"]
    elif metric_name == "exercise-is-relevant-to-user-request":
        return ["0", "1", "2", "nA"]

    return None


def extract_distribution_from_statistics(technique_id, metric_name, statistics_data, class_labels):
    """Extract distribution from statistics data for a specific technique."""
    if technique_id not in statistics_data:
        return None

    tech_data = statistics_data[technique_id]

    # For boolean metrics
    if class_labels == ["False", "True"]:
        false_count = tech_data.get("false_count", 0)
        true_count = tech_data.get("true_count", 0)
        return [false_count, true_count]

    # For enum metrics
    if "counts" in tech_data:
        counts = tech_data["counts"]
        return [counts.get(label, 0) for label in class_labels]

    return None


def extract_support_from_statistics(technique_id, statistics_data):
    """Extract support (total) from statistics data."""
    if technique_id not in statistics_data:
        return None
    return statistics_data[technique_id].get("total", None)


def extract_support_from_classification(technique_id, classification_data):
    """Extract support from classification data's support.total property."""
    if technique_id not in classification_data:
        return None
    return classification_data[technique_id].get("support", {}).get("total", None)


def generate_metric_table(
    metric_key, classification_data, statistics_data, metrics_config, output_dir
):
    """Generate a LaTeX table for a single metric."""
    metric_name = metric_key.replace("_", "-")

    # Get metric info
    metric_info = next((m for m in metrics_config.metrics if m.metric_id == metric_name), None)
    # Remove emojis and clean up the title for LaTeX
    if metric_info and metric_info.human_metric:
        # Remove emoji characters and clean up
        # First remove all non-ASCII characters (emojis)
        metric_title = re.sub(r"[^\x00-\x7F]+", "", metric_info.human_metric)
        # Remove emoji-related numbers at the start (e.g., "3 " from "3️⃣ ")
        metric_title = re.sub(r"^[\d\s]+(?=[A-Z])", "", metric_title)
        # Remove any emoji symbols that might remain
        metric_title = re.sub(r"[🔘️⃣]+", "", metric_title)
        metric_title = metric_title.strip()
        # Remove or replace newlines with spaces
        metric_title = metric_title.replace("\n", " ").replace("\\n", " ")
        # Remove double backslashes
        metric_title = metric_title.replace("\\\\", "")
        # Escape LaTeX special characters
        latex_special_chars = {
            "&": r"\&",
            "%": r"\%",
            "$": r"\$",
            "#": r"\#",
            "_": r"\_",
            "{": r"\{",
            "}": r"\}",
            "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}",
        }
        for char, replacement in latex_special_chars.items():
            metric_title = metric_title.replace(char, replacement)
        # Clean up multiple spaces
        metric_title = " ".join(metric_title.split())
    else:
        metric_title = metric_name

    # Get class labels for this metric
    class_labels = get_class_labels(metric_name, metrics_config, statistics_data)
    if not class_labels:
        logger.warning(f"Could not determine class labels for {metric_name}")
        return None

    # Collect all techniques for this metric (excluding ground truth)
    table_rows = []
    groundtruth_data = None

    # First, get ground truth data from statistics
    if "expert/kortemeyer" in statistics_data:
        gt_distribution = extract_distribution_from_statistics(
            "expert/kortemeyer", metric_name, statistics_data, class_labels
        )
        gt_support = extract_support_from_statistics("expert/kortemeyer", statistics_data)
        groundtruth_data = {"distribution": gt_distribution, "support": gt_support}

    # Then get all other techniques from classification
    for technique_id, stats in classification_data.items():
        if technique_id == "expert/kortemeyer":
            continue  # Skip ground truth in main rows

        try:
            # Extract metrics from classification
            f1 = stats["f1"]["macro"]
            precision = stats["precision"]["macro"]
            recall = stats["recall"]["macro"]
            accuracy = stats["accuracy"]

            # Extract distribution and support from statistics
            distribution = extract_distribution_from_statistics(
                technique_id, metric_name, statistics_data, class_labels
            )
            support = extract_support_from_classification(technique_id, classification_data)

            row_data = {
                "technique": technique_id,
                "f1": round(f1, 3),
                "precision": round(precision, 3),
                "recall": round(recall, 3),
                "accuracy": round(accuracy, 3),
                "distribution": distribution,
                "support": support,
            }

            table_rows.append(row_data)

        except Exception as e:
            logger.warning(f"Error processing {metric_name}, {technique_id}: {e}")
            continue

    # Sort rows by F1 score descending
    table_rows.sort(key=lambda x: x["f1"], reverse=True)

    # Generate LaTeX content
    content = []
    content.append(r"\begin{table}")  # H requires \usepackage{float}
    content.append(r"\begin{sheetcenter}")
    content.append(r"\footnotesize")

    # Build column specification
    num_dist_cols = len(class_labels)
    col_spec = "lcccc" + "c" * num_dist_cols + "c"
    content.append(f"\\begin{{tabular}}{{{col_spec}}}")
    content.append(r"\hline")

    # Header rows using multicolumn for proper grouping
    # Column 1: empty, Columns 2-5: Macro scores, Columns 6-(6+num_dist_cols-1): Distribution, Last column: Support
    header1_parts = []
    header1_parts.append("")  # Empty for Model/Technique column
    header1_parts.append(r"\multicolumn{4}{c}{Macro}")  # F1, Precision, Recall, Accuracy
    header1_parts.append(
        f"\\multicolumn{{{num_dist_cols}}}{{c}}{{Distribution}}"
    )  # Distribution columns
    header1_parts.append("")  # Empty for Support column
    header1 = " & ".join(header1_parts) + " \\\\"
    content.append(header1)

    # Build header with class labels
    header2_parts = ["Model/Technique", "F1", "Precision", "Recall", "Accuracy"]

    # Prepare class labels for header, escaping underscore in "not_set"
    header_display_labels = []
    for label in class_labels:
        if label == "not_set":
            header_display_labels.append("not\\_set")  # Escape underscore for LaTeX header
        else:
            header_display_labels.append(label)

    header2_parts.extend(header_display_labels)
    # Only add superscript if not_set or invalid are in class labels
    support_header = (
        r"Support\textsuperscript{*}"
        if ("not_set" in class_labels or "invalid" in class_labels)
        else "Support"
    )
    header2_parts.append(support_header)
    header2 = " & ".join(header2_parts) + " \\\\"
    content.append(header2)
    content.append(r"\hline")

    # Add ground truth row if available
    if groundtruth_data and groundtruth_data["distribution"]:
        # Escape LaTeX special characters in technique name
        gt_name_raw = "Ground Truth (expert/kortemeyer)"
        escaped_name = (
            gt_name_raw.replace("_", r"\_")
            .replace("&", r"\&")
            .replace("#", r"\#")
            .replace("$", r"\$")
        )
        gt_row_parts = [f"\\tiny{{{escaped_name}}}"]
        gt_row_parts.extend(["—"] * 4)  # F1, Precision, Recall, Accuracy
        gt_row_parts.extend([str(val) for val in groundtruth_data["distribution"]])
        gt_row_parts.append(
            str(groundtruth_data["support"]) if groundtruth_data["support"] else "—"
        )
        content.append(" & ".join(gt_row_parts) + " \\\\")
        content.append(r"\midrule")

    # Add all other rows
    for row in table_rows:
        technique_id_raw = row["technique"]
        parts = technique_id_raw.split("/")

        formatted_technique_string_for_cell: str

        # Helper to escape parts
        def escape_part(part_str):
            return (
                part_str.replace("_", r"\_")
                .replace("&", r"\&")
                .replace("#", r"\#")
                .replace("$", r"\$")
            )

        if len(parts) > 4:  # Three lines
            line1_raw = parts[0] + "/" + parts[1]
            line2_raw = parts[2] + "/" + parts[3]
            line3_raw = "/".join(parts[4:])
            formatted_technique_string_for_cell = (
                f"\\tiny{{{escape_part(line1_raw)}}} \\\\ "
                f"\\tiny{{{escape_part(line2_raw)}}} \\\\ "
                f"\\tiny{{{escape_part(line3_raw)}}}"
            )
        elif len(parts) > 2:  # Two lines
            line1_raw = parts[0] + "/" + parts[1]
            line2_raw = "/".join(parts[2:])
            formatted_technique_string_for_cell = (
                f"\\tiny{{{escape_part(line1_raw)}}} \\\\ " f"\\tiny{{{escape_part(line2_raw)}}}"
            )
        else:  # Single line
            formatted_technique_string_for_cell = f"\\tiny{{{escape_part(technique_id_raw)}}}"

        row_parts = [formatted_technique_string_for_cell]
        row_parts.append(f"${row['f1']:.3f}$")
        row_parts.append(f"${row['precision']:.3f}$")
        row_parts.append(f"${row['recall']:.3f}$")
        row_parts.append(f"${row['accuracy']:.3f}$")

        # Add distribution values
        if row["distribution"]:
            row_parts.extend([str(val) for val in row["distribution"]])
        else:
            row_parts.extend(["—"] * num_dist_cols)

        # Add support
        row_parts.append(str(row["support"]) if row["support"] else "—")

        content.append(" & ".join(row_parts) + " \\\\")

    content.append(r"\hline")
    content.append(r"\end{tabular}")
    content.append(r"\end{sheetcenter}")
    content.append(r"\vspace{0.5em}")

    # Only add support value footnote if not_set or invalid are in class labels
    if "not_set" in class_labels or "invalid" in class_labels:
        content.append(
            r"{\scriptsize \textsuperscript{*}Support values exclude invalid/not\_set entries and are used for score calculations.}"
        )

    content.append(
        f"\\caption{{{metric_name}: Performance scores with respect to the ground truth as well as label distribution for all LLM evaluation runs.}}"
    )
    content.append(f"\\label{{tab:{metric_key}}}")
    content.append(r"\end{table}")

    # Save to file
    output_file = output_dir / f"{metric_key}.tex"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(content))

    return output_file


def main():
    # Load the analysis JSON file
    input_file = get_data_dir() / "2025-06-02_21-58-50_analysis.json"
    output_dir = get_single_evals_dir() / "tables_by_metric"

    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(input_file, "r") as f:
        data = json.load(f)

    if "classification" not in data or "statistics" not in data:
        raise ValueError("JSON file must contain both 'classification' and 'statistics' keys.")

    # Load metrics configuration
    metrics_config = MetricsConfig.load("metrics_002")

    # Process all metrics
    all_metrics = set()
    all_metrics.update(data["classification"]["boolean_metrics"].keys())
    all_metrics.update(data["classification"]["ordinal_metrics"].keys())

    generated_files = []

    for metric_key in sorted(all_metrics):
        metric_name = metric_key.replace("_", "-")

        # Determine which dictionaries contain this metric
        if metric_name in metrics_config.bool_metrics:
            classification_dict = data["classification"]["boolean_metrics"]
            statistics_dict = data["statistics"]["boolean_metrics"]
        else:
            classification_dict = data["classification"]["ordinal_metrics"]
            statistics_dict = data["statistics"]["enum_metrics"]

        if metric_key not in classification_dict or metric_key not in statistics_dict:
            continue

        # Generate table for this metric
        output_file = generate_metric_table(
            metric_key,
            classification_dict[metric_key],
            statistics_dict[metric_key],
            metrics_config,
            output_dir,
        )

        if output_file:
            generated_files.append(output_file)
            logger.info(f"Generated table for {metric_key}: {output_file}")

    # Create concatenated file with all tables
    if generated_files:
        concatenated_file = output_dir / "_all_by_metric_tables.tex"
        with open(concatenated_file, "w", encoding="utf-8") as outfile:
            # Add a header comment
            outfile.write("% All metric tables concatenated in alphabetical order\n\n")

            # Read and write each table file in alphabetical order
            for table_file in sorted(generated_files):
                with open(table_file, "r", encoding="utf-8") as infile:
                    outfile.write(f"\n% Table from {table_file.name}\n")
                    outfile.write(infile.read())
                    outfile.write("\n\n")

        logger.info(f"Created concatenated file: {concatenated_file}")

    print(f"\nGenerated {len(generated_files)} LaTeX tables in {output_dir}")
    print(f"Files can be included in LaTeX with: \\input{{{output_dir}/metric_key.tex}}")
    print(f"All tables are also available in: \\input{{{output_dir}/_all_by_metric_tables.tex}}")


if __name__ == "__main__":
    main()
