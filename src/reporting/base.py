"""Base class for report generators."""

import json
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.figure import Figure

from src.utils.logger import get_logger
from src.utils.paths import get_output_dir

logger = get_logger(__name__)


class BaseReportGenerator(ABC):
    """Base class for report generators.

    This class provides common functionality for loading analysis data,
    setting up output directories, and saving report files.
    """

    def __init__(self, analysis_file: Path):
        """Initialize the report generator.

        Args:
            analysis_file: Path to the analysis JSON file
        """
        self.analysis_file = analysis_file
        self.analysis_data: Optional[Dict[str, Any]] = None

        # Set up plotting style
        plt.style.use("default")  # Reset to default style
        sns.set_theme()  # Apply seaborn defaults
        sns.set_palette("husl")  # Set color palette

        # Create output directory
        self.output_dir = get_output_dir() / "reports" / analysis_file.stem
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_analysis_data(self) -> None:
        """Load analysis data from JSON file."""
        try:
            logger.info(f"Loading analysis data from {self.analysis_file}")
            with open(self.analysis_file, "r") as f:
                self.analysis_data = json.load(f)
        except Exception as e:
            logger.error(f"Error loading analysis data: {e}")
            raise

    def save_figure(self, figure: Figure, filename: str) -> Path:
        """Save a matplotlib figure to file.

        Args:
            figure: The figure to save
            filename: Name for the output file (without extension)

        Returns:
            Path to the saved file
        """
        output_path = self.output_dir / f"{filename}.png"
        figure.savefig(output_path, bbox_inches="tight", dpi=300)
        plt.close(figure)  # Clean up
        return output_path

    @abstractmethod
    def generate_report(self) -> None:
        """Generate the report.

        This method should be implemented by subclasses to generate
        their specific reports and visualizations.
        """
        pass

    def add_interpretation_text(
        self, figure: Figure, text: str, position: tuple[float, float]
    ) -> None:
        """Add interpretation text to a figure.

        Args:
            figure: The figure to add text to
            text: The text to add
            position: (x, y) coordinates for the text, in figure coordinates
        """
        figure.text(
            position[0],
            position[1],
            text,
            fontsize=8,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
            wrap=True,
        )
