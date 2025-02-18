"""Base interface for evaluation methods."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple, Union

from pydantic import BaseModel


class EvaluationMethod(ABC):
    """Base class for all evaluation methods.

    This abstract class defines the interface that all evaluation methods must implement.
    Each evaluation method represents a different approach to evaluating exercises
    (e.g., LLM as a judge, automated testing, etc.).
    """

    @abstractmethod
    async def evaluate(
        self,
        technique_config: Dict[str, Any],
        exercise_data: Dict[str, Any],
        technique_data: Dict[str, Any],
        metric_config: Dict[str, Any],
    ) -> List[Tuple[Union[float, bool], Dict[str, Any]]]:
        """Evaluate an exercise using this method.

        This is an asynchronous method that evaluates exercises using the configured technique.
        It should handle its own concurrency and respect the configured limits for
        simultaneous evaluations.

        Args:
            technique_config: Configuration for the specific technique being used,
                            including method-specific settings like prompt_id, model overrides, etc.
            exercise_data: The exercise data to evaluate.
            technique_data: Additional data needed by the technique for evaluation
                          (e.g., prompt inputs, context, etc.).
            metric_config: Configuration for the metric being evaluated.

        Returns:
            A list of tuples, each containing:
            - The computed evaluation score (float for regular metrics, bool for checkbox metrics)
            - A dictionary with complete technique metadata (including the LLM response,
              rendered prompt, any extra debug information, etc.)

        Raises:
            ValueError: If the evaluation fails or required data is missing.
        """
        pass
