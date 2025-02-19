"""Script to generate reports from analysis results."""

from pathlib import Path

import click  # type: ignore

from src.config import config
from src.reporting.report_generator import ReportGenerator
from src.utils.logger import get_logger
from src.utils.paths import get_output_dir

logger = get_logger(__name__)


@click.command()
@click.option(
    "--analysis-file",
    default=None,
    help="Path to analysis JSON file (relative to output/analysis/). If not provided, uses the file specified in config.",
)
def main(analysis_file: str | None) -> None:
    """Generate reports from analysis results.

    Args:
        analysis_file: Optional path to analysis JSON file
    """
    try:
        # Get analysis file path
        if analysis_file:
            analysis_path = get_output_dir() / "analysis" / analysis_file
        else:
            # Use the analysis file specified in config
            analysis_path = (
                get_output_dir() / "analysis" / config.evaluation.reporting.analysis_file
            )

        if not analysis_path.exists():
            logger.error(f"Analysis file not found: {analysis_path}")
            return

        # Initialize report generator
        generator = ReportGenerator(analysis_path)

        # Generate report
        generator.generate_report()

        logger.info("Report generation completed successfully")

    except Exception as e:
        logger.error(f"Error generating report: {e}")
        raise


if __name__ == "__main__":
    main()
