import json
from collections import defaultdict

from data.exploratory_metrics import EXPLORATORY_METRICS
from src.schemas.metric_config_schema import MetricsConfig
from src.utils.paths import get_data_dir, get_single_evals_dir


def process_model_name(model_name):
    """Return the full model name with escaped underscores."""
    return model_name.replace("_", r"\_")


def get_short_model_name(model_name):
    """Extract just the model type and parameters (e.g., 'gpt-4o' or 'o3-mini/low')."""
    parts = model_name.split("/")
    # Look for the model type (gpt-4o, o3-mini) and any parameters (low, medium, high)
    model_parts = []
    for part in parts:
        if any(x in part.lower() for x in ["gpt", "o3"]):
            model_parts.append(part)
        elif part.lower() in ["low", "medium", "high"]:
            model_parts.append(part)
    return "/".join(model_parts)


def is_non_boolean_metric(metric_name):
    """Return True if the metric is ordinal/categorical rather than boolean."""
    metrics_config = MetricsConfig.load("metrics_002")
    return metric_name in metrics_config.categorical_metrics


def get_metric_type_marker(metric_name):
    """Return a LaTeX-compatible marker for radio/numerical metrics."""
    metrics_config = MetricsConfig.load("metrics_002")
    metric = next((m for m in metrics_config.metrics if m.metric_id == metric_name), None)
    if metric is None:
        return ""

    if metric.radio_only and not metric.numerical_only:
        return r"$^{\text{radio}}$"
    elif metric.numerical_only and not metric.radio_only:
        return r"$^{\text{num}}$"
    return ""


def main():
    # Load the analysis JSON file
    input_file = get_data_dir() / "2025-06-02_21-58-50_analysis.json"
    output_file = get_single_evals_dir() / "weighted_metrics_table.tex"
    output_file_simple = get_single_evals_dir() / "weighted_metrics_table_simple.tex"
    output_file_simple_short = get_single_evals_dir() / "weighted_metrics_table_simple_short.tex"
    output_file_short = get_single_evals_dir() / "weighted_metrics_table_short.tex"

    with open(input_file, "r") as f:
        data = json.load(f)

    if "classification" not in data:
        raise ValueError("JSON file must contain a top-level key 'classification'.")

    # Load metrics configuration
    metrics_config = MetricsConfig.load("metrics_002")

    table_rows = []

    # Process metrics from the classification data
    # Get all metrics from both boolean and ordinal metrics
    all_metrics = set()
    all_metrics.update(data["classification"]["boolean_metrics"].keys())
    all_metrics.update(data["classification"]["ordinal_metrics"].keys())

    for metric_key in all_metrics:
        metric_name = metric_key.replace("_", "-")
        # Use bool_metrics and categorical_metrics from MetricsConfig
        metrics_dict = (
            data["classification"]["boolean_metrics"]
            if metric_name in metrics_config.bool_metrics
            else data["classification"]["ordinal_metrics"]
        )

        if metric_key not in metrics_dict:
            continue

        best_f1 = -1
        best_model_metrics = None
        best_technique = ""

        for technique_id, stats in metrics_dict[metric_key].items():
            try:
                # Extract weighted metrics
                f1 = stats["f1"]["weighted"]
                precision = stats["precision"]["weighted"]
                recall = stats["recall"]["weighted"]
                accuracy = stats["accuracy"]

                if f1 > best_f1:
                    best_f1 = f1
                    best_model_metrics = {
                        "accuracy": accuracy,
                        "precision": precision,
                        "recall": recall,
                        "f1": f1,
                    }
                    best_technique = technique_id
            except Exception as e:
                print(f"Error processing metrics for {metric_name}, {technique_id}: {e}")
                continue

        if best_model_metrics is not None:
            # Format metric name for LaTeX
            metric_name_latex = metric_name
            if is_non_boolean_metric(metric_name_latex):
                metric_name_latex += "*"
            metric_name_latex += get_metric_type_marker(metric_name_latex)
            best_technique_latex = process_model_name(best_technique)
            best_technique_short = get_short_model_name(best_technique)

            # Add row to table
            table_rows.append(
                (
                    metric_name_latex,
                    round(best_model_metrics["f1"], 3),
                    round(best_model_metrics["precision"], 3),
                    round(best_model_metrics["recall"], 3),
                    round(best_model_metrics["accuracy"], 3),
                    best_technique_latex,
                    best_technique_short,
                )
            )

    # Sort rows by F1 score descending
    table_rows.sort(key=lambda x: x[1], reverse=True)

    def generate_table_content(rows, include_prec_recall=True, use_short_model=False):
        content = []
        content.append(r"\begin{table}")
        content.append(r"\begin{sheetcenter}")
        if include_prec_recall:
            content.append(r"\begin{tabular}{lccccl}")
        else:
            content.append(r"\begin{tabular}{lccl}")
        content.append(r"\hline")

        if include_prec_recall:
            content.append("&Weighted&Weighted&Weighted&&\\\\")
            content.append("Metric & F1 & Precision & Recall & Accuracy & Model \\\\")
        else:
            content.append("&&\\\\")
            content.append("Metric & F1 & Accuracy & Model \\\\")
        content.append(r"\hline")

        last_f1 = None
        for row in rows:
            metric, f1_val, prec, rec, acc, model, model_short = row

            # Add midrule for F1 score thresholds
            if last_f1 is not None:
                if (
                    (last_f1 >= 0.9 and f1_val < 0.9)
                    or (last_f1 >= 0.8 and f1_val < 0.8)
                    or (last_f1 >= 0.5 and f1_val < 0.5)
                ):
                    content.append(r"\midrule")
            last_f1 = f1_val

            # Check if metric is in insufficient metrics set
            metric_base = metric.replace("*", "")  # Remove asterisk if present
            # Remove radio/num markers for exploratory check
            metric_base = (
                metric_base.replace(r"$^{\text{radio}}$", "")
                .replace(r"$^{\text{num}}$", "")
                .strip()
            )
            is_exploratory = metric_base in EXPLORATORY_METRICS

            # Style wrapper for exploratory metrics
            style_start = r"\small{\textcolor{gray}{" if is_exploratory else ""
            style_end = "}}" if is_exploratory else ""

            # Model column styling
            model_style_start = r"\textcolor{gray}{" if is_exploratory else ""
            model_style_end = "}" if is_exploratory else ""

            # Create the row content with individual cell styling
            if include_prec_recall:
                model_name = model_short if use_short_model else f"\\tiny{{{model}}}"
                content.append(
                    f"{style_start}{metric}{style_end} &"
                    f"{style_start}$ {f1_val:.3f} ${style_end} &"
                    f"{style_start}$ {prec:.3f} ${style_end} &"
                    f"{style_start}$ {rec:.3f} ${style_end} &"
                    f"{style_start}$ {acc:.3f} ${style_end} &"
                    f"{model_style_start}{model_name}{model_style_end} \\\\"
                )
            else:
                model_name = model_short if use_short_model else f"\\tiny{{{model}}}"
                content.append(
                    f"{style_start}{metric}{style_end} &"
                    f"{style_start}$ {f1_val:.3f} ${style_end} &"
                    f"{style_start}$ {acc:.3f} ${style_end} &"
                    f"{model_style_start}{model_name}{model_style_end} \\\\"
                )

        content.append(r"\hline")
        content.append(r"\end{tabular}")
        content.append(r"\end{sheetcenter}")
        # Add legend below the table
        content.append(r"\vspace{0.5em}")
        content.append(r"\raggedright\footnotesize{* Multi-category metric (non-boolean)}")
        content.append(r"\quad\footnotesize{$^{\text{radio}}$ Radio-only metric}")
        content.append(r"\quad\footnotesize{$^{\text{num}}$ Numerical-only metric}")
        content.append(r"\end{table}")
        return content

    # Generate all four table versions
    table_content = generate_table_content(
        table_rows, include_prec_recall=True, use_short_model=False
    )
    table_content_simple = generate_table_content(
        table_rows, include_prec_recall=False, use_short_model=False
    )
    table_content_simple_short = generate_table_content(
        table_rows, include_prec_recall=False, use_short_model=True
    )
    table_content_short = generate_table_content(
        table_rows, include_prec_recall=True, use_short_model=True
    )

    # Save all tables to files
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(table_content))
    with open(output_file_simple, "w", encoding="utf-8") as f:
        f.write("\n".join(table_content_simple))
    with open(output_file_simple_short, "w", encoding="utf-8") as f:
        f.write("\n".join(table_content_simple_short))
    with open(output_file_short, "w", encoding="utf-8") as f:
        f.write("\n".join(table_content_short))
    print(
        f"LaTeX tables saved to {output_file}, {output_file_simple}, {output_file_simple_short}, and {output_file_short}"
    )


if __name__ == "__main__":
    main()
