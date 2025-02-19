"""Base classes for analysis steps."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Generic, TypeVar

from src.schemas.automated_annotations_schema import Annotations

T = TypeVar("T")


class AnalysisStep(Generic[T], ABC):
    """Abstract base class for analysis steps."""

    @abstractmethod
    def analyze(self, annotations: Annotations) -> T:
        """Run analysis on annotations.

        Args:
            annotations: The annotations to analyze

        Returns:
            Analysis results in format specific to each analysis step
        """
        pass


class AnalysisRunner:
    """Runs multiple analysis steps on annotations."""

    def __init__(self):
        """Initialize the analysis runner."""
        self.steps: Dict[str, AnalysisStep[Any]] = {}

    def register_step(self, name: str, step: AnalysisStep[Any]) -> None:
        """Register an analysis step.

        Args:
            name: Name of the analysis step
            step: The analysis step to register
        """
        self.steps[name] = step

    def run_analysis(self, annotations: Annotations) -> Dict[str, Any]:
        """Run all registered analysis steps.

        Args:
            annotations: The annotations to analyze

        Returns:
            Dictionary mapping step names to their results
        """
        results: Dict[str, Any] = {}
        for name, step in self.steps.items():
            results[name] = step.analyze(annotations)
        return results
