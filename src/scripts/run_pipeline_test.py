"""Script to run the pipeline integration test."""

import pytest


def main() -> None:
    """Run the pipeline integration test."""
    pytest.main(["tests/test_pipeline_integration.py", "-v", "-m", "integration"])


if __name__ == "__main__":
    main()
