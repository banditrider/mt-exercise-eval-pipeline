"""Script to analyze normalization failures across result files.

This script analyzes the result files in the output/results directory to identify and report
values that failed to normalize properly during the evaluation process. It tracks:

1. Values that were converted to 'invalid' or 'not_set'
2. Boolean values that failed strict validation
3. The original values and their types that caused the failures

The script outputs two types of reports:
1. A per-technique breakdown showing metrics with failures and their counts
2. A detailed summary table of all failed values with their types and occurrence counts

Usage:
    poetry run analyze-normalization-failures

The script uses the same configuration as the annotation aggregator to find and process
result files, making it easy to analyze the same set of evaluations.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set

import click
from rich.console import Console
from rich.table import Table

from src.config import config
from src.schemas.metrics_schema import METRIC_TYPE_MAPPING, validate_strict_bool
from src.utils.logger import get_logger
from src.utils.paths import get_results_dir
from src.utils.score_entries import find_result_files, process_result_files

logger = get_logger(__name__)
console = Console()


class NormalizationAnalyzer:
    """Analyze normalization failures in result files.

    This class processes result files to identify values that failed to normalize properly.
    It tracks failures by technique and metric, maintaining counts and the original values
    that caused the failures. The analyzer handles both enum metrics (which can normalize
    to 'invalid' or 'not_set') and boolean metrics (which must pass strict validation).

    Attributes:
        run_folders: List of folders to analyze, from config
        failures_by_technique: Nested dict tracking failures by technique and metric
        total_evaluations: Count of total evaluations for context
        failed_values: Nested dict tracking unique failed values with their types
        total_failures: Total count of all normalization failures
    """

    def __init__(self):
        """Initialize the analyzer with empty tracking structures."""
        self.run_folders = config.evaluation.aggregation.run_folders
        # Track failures by technique and metric
        self.failures_by_technique: Dict[str, Dict[str, Counter]] = defaultdict(
            lambda: defaultdict(Counter)
        )
        # Track total evaluations for context
        self.total_evaluations: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        # Track unique values that failed (now as (repr, type) pairs)
        self.failed_values: Dict[str, Dict[str, Counter]] = defaultdict(
            lambda: defaultdict(Counter)
        )
        # Track total failures for summary
        self.total_failures = 0

    def process_run_folder(self, run_folder: str) -> None:
        """Process a single run folder to find and analyze result files.

        Args:
            run_folder: Name of the folder to process, relative to results directory
        """
        run_path = get_results_dir() / run_folder
        if not run_path.exists():
            logger.error(f"Run folder not found: {run_path}")
            return

        logger.info(f"Processing run folder: {run_folder}")

        # Find all result files
        result_files = find_result_files(run_path)
        if not result_files:
            logger.warning(f"No result files found in {run_folder}")
            return

        # Process result files
        score_entries = process_result_files(result_files, run_folder)
        logger.info(f"Found {len(score_entries)} score entries in {run_folder}")

        # Analyze each score entry
        for entry in score_entries:
            self._analyze_score_entry(entry)

    def _analyze_score_entry(self, entry) -> None:
        """Analyze a single score entry for normalization failures.

        This method checks if the raw score value failed to normalize properly based on
        its expected metric type. It handles both boolean and enum metrics differently:
        - Boolean metrics must pass strict validation
        - Enum metrics must not normalize to 'invalid' or 'not_set'

        Args:
            entry: ScoreEntry object containing the evaluation result
        """
        metric_id = entry.metric_id
        technique_id = entry.technique_id
        raw_score = entry.raw_score

        # Skip if no raw score
        if raw_score is None:
            return

        # Get the expected type for this metric
        metric_type = METRIC_TYPE_MAPPING.get(metric_id)
        if not metric_type:
            logger.warning(f"Unknown metric type for {metric_id}")
            return

        # Track total evaluations for context
        self.total_evaluations[technique_id][metric_id] += 1

        try:
            # Handle boolean metrics
            if metric_type == bool:
                try:
                    validate_strict_bool(raw_score)
                except ValueError:
                    key = (repr(raw_score), type(raw_score).__name__)
                    self.failures_by_technique[technique_id][metric_id]["invalid"] += 1
                    self.failed_values[technique_id][metric_id][key] += 1
                    self.total_failures += 1
                return

            # Handle enum metrics
            if hasattr(metric_type, "INVALID") and hasattr(metric_type, "NOT_SET"):
                normalized = metric_type._normalize_value(raw_score)
                if normalized in [metric_type.INVALID, metric_type.NOT_SET]:
                    key = (repr(raw_score), type(raw_score).__name__)
                    self.failures_by_technique[technique_id][metric_id][normalized] += 1
                    self.failed_values[technique_id][metric_id][key] += 1
                    self.total_failures += 1

        except Exception as e:
            logger.error(f"Error processing {metric_id} for {technique_id}: {e}")

    def analyze(self) -> None:
        """Run the complete analysis process.

        This method processes all run folders and outputs the results in a formatted
        table. It handles any errors that occur during processing and ensures proper
        logging of the analysis progress.
        """
        try:
            logger.info("Starting normalization failure analysis")

            # Process each run folder
            for run_folder in self.run_folders:
                self.process_run_folder(run_folder)

            # Output results
            self._output_results()

        except Exception as e:
            logger.error(f"Error during analysis: {e}")
            raise

    def _output_results(self) -> None:
        """Output the analysis results in formatted tables.

        This method generates two types of output:
        1. A per-technique breakdown showing metrics with failures and their counts
        2. A detailed summary table of all failed values with their types and counts

        The output uses rich tables for clear formatting and includes:
        - Total number of failures
        - Breakdown by technique and metric
        - Original values that failed and their types
        - Count of occurrences for each failed value
        """
        if not self.failures_by_technique:
            console.print("[yellow]No normalization failures found.[/yellow]")
            return

        # Print summary
        console.print(
            f"\n[bold green]Total normalization failures: {self.total_failures}[/bold green]"
        )

        # Create a table for each technique
        for technique_id, metric_failures in sorted(self.failures_by_technique.items()):
            console.print(f"\n[bold blue]Technique: {technique_id}[/bold blue]")

            table = Table(show_header=True, header_style="bold magenta")
            table.add_column("Metric")
            table.add_column("Total Evaluations")
            table.add_column("Invalid Count")
            table.add_column("Not Set Count")
            table.add_column("Failed Values")

            for metric_id, failures in sorted(metric_failures.items()):
                total = self.total_evaluations[technique_id][metric_id]
                invalid_count = failures.get("invalid", 0)
                not_set_count = failures.get("not_set", 0)
                failed_values = [
                    f"{val[0]} ({val[1]})"
                    for val in sorted(self.failed_values[technique_id][metric_id])
                ]

                # Only show metrics that had failures
                if invalid_count > 0 or not_set_count > 0:
                    table.add_row(
                        metric_id,
                        str(total),
                        str(invalid_count),
                        str(not_set_count),
                        ", ".join(failed_values) if failed_values else "-",
                    )

            console.print(table)

        # Output summary table of all failed values with type and count
        console.print("\n[bold red]Summary of All Failed Values[/bold red]")
        summary_table = Table(show_header=True, header_style="bold yellow")
        summary_table.add_column("Technique")
        summary_table.add_column("Metric")
        summary_table.add_column("Value")
        summary_table.add_column("Type")
        summary_table.add_column("Count")

        for technique_id, metrics in sorted(self.failed_values.items()):
            for metric_id, value_counter in sorted(metrics.items()):
                for (val_repr, val_type), count in value_counter.most_common():
                    summary_table.add_row(technique_id, metric_id, val_repr, val_type, str(count))
        console.print(summary_table)


@click.command()
def main() -> None:
    """Analyze normalization failures across result files.

    This is the main entry point for the script. It creates a NormalizationAnalyzer
    instance and runs the analysis process, handling any errors that occur.
    """
    try:
        analyzer = NormalizationAnalyzer()
        analyzer.analyze()
    except Exception as e:
        logger.error(f"Error during analysis: {e}")
        raise


if __name__ == "__main__":
    main()
