"""Registry of evaluation methods."""

from typing import Dict, Type

from src.evaluation_methods import EvaluationMethod
from src.evaluation_methods.llm_as_a_judge.method import LLMAsJudgeMethod
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Registry of evaluation methods
EVALUATION_METHODS: Dict[str, Type[EvaluationMethod]] = {
    "llm-as-a-judge": LLMAsJudgeMethod,
}


def get_evaluation_method(method_id: str) -> Type[EvaluationMethod]:
    """Get the evaluation method class for a given method ID.

    Args:
        method_id: The method identifier string.

    Returns:
        The evaluation method class.

    Raises:
        ValueError: If the method ID is not registered.
    """
    if method_id not in EVALUATION_METHODS:
        raise ValueError(f"Unknown evaluation method: {method_id}")
    return EVALUATION_METHODS[method_id]


def register_method(method_name: str, method_class: Type[EvaluationMethod]) -> None:
    """Register a new evaluation method.

    Args:
        method_name: Name of the method to register
        method_class: Class implementing the EvaluationMethod interface

    Raises:
        ValueError: If method_name is already registered
    """
    if method_name in EVALUATION_METHODS:
        raise ValueError(f"Method {method_name} is already registered")

    EVALUATION_METHODS[method_name] = method_class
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
    if method_name not in EVALUATION_METHODS:
        raise ValueError(
            f"Method {method_name} not found. Available methods: {list(EVALUATION_METHODS.keys())}"
        )

    method_class = EVALUATION_METHODS[method_name]
    return method_class()
