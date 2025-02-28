#!/bin/bash
# Script to run the filter_aggregated_annotations.py script

# Change to the project root directory
cd "$(dirname "$0")/.."

# Activate the virtual environment if using one
# source venv/bin/activate

# Run the Python script
echo "Running annotation filter script..."
python -m src.scripts.filter_aggregated_annotations "$@"

# Exit with the Python script's exit code
exit $?
