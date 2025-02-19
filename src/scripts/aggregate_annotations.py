"""Script to aggregate human and automated annotations."""

import click  # type: ignore

from src.utils.annotation_aggregator import AnnotationAggregator
from src.utils.logger import get_logger

logger = get_logger(__name__)


@click.command()
def main() -> None:
    """Aggregate human and automated annotations."""
    try:
        logger.info("Starting annotation aggregation")
        aggregator = AnnotationAggregator()
        output_file = aggregator.aggregate()

        if output_file:
            logger.info(f"Successfully aggregated annotations to {output_file}")
        else:
            logger.error("Failed to aggregate annotations")

    except Exception as e:
        logger.error(f"Error during aggregation: {e}")
        raise


if __name__ == "__main__":
    main()
