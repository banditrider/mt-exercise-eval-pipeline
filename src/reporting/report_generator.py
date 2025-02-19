"""Main report generator implementation."""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import seaborn as sns
from matplotlib.figure import Figure

from src.reporting.base import BaseReportGenerator
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ReportGenerator(BaseReportGenerator):
    """Main report generator for analysis results."""

    # Interpretation text for different metrics
    BOOLEAN_INTERPRETATIONS = {
        "agreement": "Agreement %: 0 = no match, 100 = perfect agreement",
        "phi": "Phi: -1 = perfect negative correlation; 0 = no correlation; +1 = perfect positive correlation",
        "kappa": "Kappa: Values near 1 indicate strong agreement beyond chance",
    }

    ORDINAL_INTERPRETATIONS = {
        "agreement": "Agreement %: 0 = no exact match, 100 = complete match",
        "spearman": "Spearman: -1 = perfect inverse ranking; 0 = no ranking association; +1 = perfect rank order",
        "kendall": "Kendall: -1 = perfect inverse ranking; 0 = no ranking association; +1 = perfect rank order",
        "weighted_kappa": "Weighted Kappa: Accounts for ordinal differences, values near 1 indicate strong agreement",
        "pearson_r": "Pearson's r: -1 = perfect negative linear correlation; 0 = no correlation; +1 = perfect positive",
        "r_squared": "r²: 0 = no variance explained; 1 = all variance explained by correlation",
    }

    def generate_boolean_report(self) -> None:
        """Generate visualizations for boolean metrics."""
        if not self.analysis_data:
            logger.error("No analysis data loaded")
            return

        boolean_metrics = self.analysis_data.get("statistics", {}).get("boolean_metrics", {})
        correlations = self.analysis_data.get("correlation", {}).get("boolean_metrics", {})

        for metric_id, techniques in boolean_metrics.items():
            # Create figure for this metric
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), height_ratios=[2, 1])
            fig.suptitle(f"Boolean Metric: {metric_id}", fontsize=14)

            # Prepare data for plotting
            technique_ids = list(techniques.keys())
            stats_data: Dict[str, List[Any]] = {
                "Technique": [],
                "Metric": [],
                "Value": [],
            }

            # Add statistics data
            for technique_id in technique_ids:
                tech_data = techniques[technique_id]
                stats_data["Technique"].extend([technique_id] * 3)
                stats_data["Metric"].extend(["Agreement", "Phi", "Kappa"])
                stats_data["Value"].extend(
                    [
                        tech_data["true_percentage"],
                        correlations.get(metric_id, {}).get(technique_id, {}).get("phi", 0),
                        correlations.get(metric_id, {}).get(technique_id, {}).get("kappa", 0),
                    ]
                )

            # Create DataFrame
            df = pd.DataFrame(stats_data)

            # Plot grouped bar chart
            sns.barplot(data=df, x="Technique", y="Value", hue="Metric", ax=ax1)
            ax1.set_title("Agreement and Correlation Metrics")
            ax1.set_ylim(-1.1, 101)  # Account for both percentages and correlations
            ax1.grid(True, alpha=0.3)

            # Add interpretation text
            interpretation_text = "\n".join(
                [f"• {text}" for text in self.BOOLEAN_INTERPRETATIONS.values()]
            )
            ax2.text(
                0.05,
                0.5,
                interpretation_text,
                fontsize=10,
                va="center",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
            )
            ax2.axis("off")

            # Adjust layout and save
            plt.tight_layout()
            self.save_figure(fig, f"boolean_metric_{metric_id}")

    def generate_ordinal_report(self) -> None:
        """Generate visualizations for ordinal metrics."""
        if not self.analysis_data:
            logger.error("No analysis data loaded")
            return

        ordinal_metrics = self.analysis_data.get("correlation", {}).get("ordinal_metrics", {})

        for metric_id, techniques in ordinal_metrics.items():
            # Create figure with subplots
            fig = plt.figure(figsize=(15, 12))
            gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
            fig.suptitle(f"Ordinal Metric: {metric_id}", fontsize=14)

            # Prepare data for plotting
            technique_ids = list(techniques.keys())
            metrics_data = {
                "agreement": (gs[0, 0], "Agreement %", (0, 100)),
                "spearman": (gs[0, 1], "Spearman Correlation", (-1, 1)),
                "kendall": (gs[1, 0], "Kendall's Tau", (-1, 1)),
                "weighted_kappa": (gs[1, 1], "Weighted Kappa", (-1, 1)),
                "pearson_r": (gs[2, 0], "Pearson's r", (-1, 1)),
                "r_squared": (gs[2, 1], "R²", (0, 1)),
            }

            # Create subplots for each metric
            for metric_name, (subplot, title, ylim) in metrics_data.items():
                ax = fig.add_subplot(subplot)
                values = [techniques[t].get(metric_name, 0) for t in technique_ids]

                # Create bar plot
                bars = ax.bar(technique_ids, values)
                ax.set_title(title)
                ax.set_ylim(ylim)
                ax.grid(True, alpha=0.3)

                # Rotate x-axis labels for better readability
                ax.set_xticklabels(technique_ids, rotation=45, ha="right")

                # Add value labels on top of bars
                for bar in bars:
                    height = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        height,
                        f"{height:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )

            # Add interpretation text box
            interpretation_text = "\n".join(
                [f"• {text}" for text in self.ORDINAL_INTERPRETATIONS.values()]
            )
            fig.text(
                0.02,
                0.02,
                interpretation_text,
                fontsize=8,
                va="bottom",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
            )

            # Adjust layout and save
            plt.tight_layout()
            self.save_figure(fig, f"ordinal_metric_{metric_id}")

    def generate_report(self) -> None:
        """Generate the complete report with all visualizations."""
        logger.info("Generating report...")

        # Load data if not already loaded
        if not self.analysis_data:
            self.load_analysis_data()

        # Generate reports for each metric type
        self.generate_boolean_report()
        self.generate_ordinal_report()

        logger.info(f"Report generation complete. Output directory: {self.output_dir}")
