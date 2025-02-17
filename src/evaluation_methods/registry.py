"""Registry for evaluation methods."""

from typing import Dict, Type

from src.evaluation_methods import EvaluationMethod
from src.evaluation_methods.llm_as_a_judge import LLMAsJudgeMethod
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Registry of available evaluation methods
_METHOD_REGISTRY: Dict[str, Type[EvaluationMethod]] = {
    "llm-as-a-judge": LLMAsJudgeMethod,
}


def register_method(method_name: str, method_class: Type[EvaluationMethod]) -> None:
    """Register a new evaluation method.

    Args:
        method_name: Name of the method to register
        method_class: Class implementing the EvaluationMethod interface

    Raises:
        ValueError: If method_name is already registered
    """
    if method_name in _METHOD_REGISTRY:
        raise ValueError(f"Method {method_name} is already registered")

    _METHOD_REGISTRY[method_name] = method_class
    logger.debug(f"Registered evaluation method: {method_name}")


def get_method(method_name: str) -> EvaluationMethod:
    """Get an instance of the specified evaluation method.

    Args:
        method_name: Name of the method to get

    Returns:
        Instance of the requested evaluation method

    Raises:
        ValueError: If method_name is not registered
    """
    if method_name not in _METHOD_REGISTRY:
        raise ValueError(
            f"Method {method_name} not found. Available methods: {list(_METHOD_REGISTRY.keys())}"
        )

    method_class = _METHOD_REGISTRY[method_name]
    return method_class()
