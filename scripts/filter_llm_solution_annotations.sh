#!/bin/bash
# Script to run the filter_aggregated_annotations.py script

# Check if at least one argument is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 <path_to_aggregated_annotations.json> [output_path]"
    exit 1
fi

# Change to the project root directory
cd "$(dirname "$0")/.."

# Activate the virtual environment if using one
# source venv/bin/activate

# Run the Python script with all provided arguments
echo "Running annotation filter script..."
poetry run python -m src.scripts.filter_aggregated_annotations "$@"

# Exit with the Python script's exit code
exit $?
