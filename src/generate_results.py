#!/usr/bin/env python3
"""
Script to run all single evaluation scripts in the correct order.
This script orchestrates the execution of various analysis scripts for the exercise evaluation pipeline.
"""

import asyncio
import logging
import subprocess
from pathlib import Path
from typing import List, Optional

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Define script groups based on dependencies
INDEPENDENT_SCRIPTS = [
    "extract.py",
    # "descriptive.py", not needed, using analysis data instead
    "random_forest_analysis.py",
    "make_conti.py",
    "count_unrealistic.py",
    "relevant.py",
    "make_graphs.py",
]

EXTRACT_DEPENDENT_SCRIPTS = [
    "augment_metrics.py",
    # "ave_metrics.py" # not needed currently
    "correl_calc_combined.py",
    "feature_correls.py",
]

DESCRIPTIVE_DEPENDENT_SCRIPTS = []

AVE_METRICS_DEPENDENT_SCRIPTS = []

# Table generation scripts
TABLE_SCRIPTS = ["make_table.py", "make_table_macro.py", "make_tables_by_metric.py", "performance_gap_plot.py"]

# Correlation graph script (depends on feature_correls.py)
CORRELATION_GRAPH_SCRIPTS = ["correlation_graph.py"]


async def run_script(script_name: str) -> bool:
    """
    Run a single evaluation script and return whether it was successful.

    Args:
        script_name: Name of the script to run

    Returns:
        bool: True if script ran successfully, False otherwise
    """
    try:
        logger.info(f"Running {script_name}...")
        result = await asyncio.create_subprocess_exec(
            "python",
            "-m",
            f"src.single_eval_scripts.{script_name[:-3]}",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        stdout, stderr = await result.communicate()

        # Print script output
        if stdout:
            print(f"\nOutput from {script_name}:")
            print(stdout.decode())

        if result.returncode == 0:
            logger.info(f"Successfully completed {script_name}")
            return True
        else:
            logger.error(f"Failed to run {script_name}")
            if stderr:
                print(f"\nErrors from {script_name}:")
                print(stderr.decode())
            return False

    except Exception as e:
        logger.error(f"Error running {script_name}: {str(e)}")
        return False


async def run_script_group(scripts: List[str], group_name: str) -> bool:
    """
    Run a group of scripts in parallel and return whether all were successful.

    Args:
        scripts: List of script names to run
        group_name: Name of the script group for logging

    Returns:
        bool: True if all scripts ran successfully, False otherwise
    """
    logger.info(f"Running {group_name} scripts...")
    tasks = [run_script(script) for script in scripts]
    results = await asyncio.gather(*tasks)
    return all(results)


async def async_main():
    """Main function to orchestrate the execution of all scripts."""
    # Create output directory if it doesn't exist
    output_dir = Path("output/single_evals")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run independent scripts first
    if not await run_script_group(INDEPENDENT_SCRIPTS, "independent"):
        logger.error("Failed to run independent scripts. Stopping execution.")
        return

    # Run scripts that depend on extract.py
    if not await run_script_group(EXTRACT_DEPENDENT_SCRIPTS, "extract-dependent"):
        logger.error("Failed to run extract-dependent scripts. Stopping execution.")
        return

    # Run correlation graph script (after extract-dependent scripts)
    if not await run_script_group(CORRELATION_GRAPH_SCRIPTS, "correlation-graph"):
        logger.error("Failed to run correlation graph script. Stopping execution.")
        return

    # Run scripts that depend on descriptive.py
    if not await run_script_group(DESCRIPTIVE_DEPENDENT_SCRIPTS, "descriptive-dependent"):
        logger.error("Failed to run descriptive-dependent scripts. Stopping execution.")
        return

    # Run scripts that depend on ave_metrics.py
    if not await run_script_group(AVE_METRICS_DEPENDENT_SCRIPTS, "ave-metrics-dependent"):
        logger.error("Failed to run ave-metrics-dependent scripts. Stopping execution.")
        return

    # Finally, generate the metric tables
    if not await run_script_group(TABLE_SCRIPTS, "table generation"):
        logger.error("Failed to generate metric tables.")
        return

    logger.info("All scripts completed successfully!")


def main():
    """Entry point for Poetry script."""
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
