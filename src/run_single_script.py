#!/usr/bin/env python3
"""
Script to run individual evaluation scripts from the single_eval_scripts directory.
Usage: poetry run results <script_name>
Example: poetry run results make_graphs
"""

import importlib
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 2:
        print("Usage: poetry run results <script_name>")
        print("Example: poetry run results make_graphs")
        sys.exit(1)

    script_name = sys.argv[1]
    if not script_name.endswith(".py"):
        script_name += ".py"

    # Check if script exists
    script_path = Path(__file__).parent / "single_eval_scripts" / script_name
    if not script_path.exists():
        print(f"Error: Script '{script_name}' not found in single_eval_scripts directory.")
        print("Available scripts:")
        for script in sorted(Path(__file__).parent.glob("single_eval_scripts/*.py")):
            if script.name != "__init__.py":
                print(f"  - {script.stem}")
        sys.exit(1)

    # Import and run the script
    try:
        print(f"\nRunning script: {script_path}")
        module_name = f"src.single_eval_scripts.{script_name[:-3]}"
        module = importlib.import_module(module_name)
        if hasattr(module, "main"):
            module.main()
        else:
            print(f"Error: Script '{script_name}' does not have a main() function.")
            sys.exit(1)
    except Exception as e:
        print(f"Error running {script_name}: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
