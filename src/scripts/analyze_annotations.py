"""Script to analyze aggregated annotations."""

import click  # type: ignore

from src.analysis.analyze_annotations import run_analysis
from src.utils.logger import get_logger

logger = get_logger(__name__)


@click.command()
def main() -> None:
    """Run analysis on aggregated annotations."""
    try:
        logger.info("Starting annotation analysis")
        output_file = run_analysis()

        if output_file:
            logger.info(f"Successfully analyzed annotations, results saved to {output_file}")
            logger.info("Analysis completed successfully")
        else:
            logger.error("Analysis failed")

    except Exception as e:
        logger.error(f"Error during analysis: {e}")
        raise


if __name__ == "__main__":
    main()
