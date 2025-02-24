"""Model running functionality."""

from typing import Any, Dict, Optional, Tuple, Type, Union

from pydantic import BaseModel  # type: ignore
from tenacity import (  # type: ignore
    AsyncRetrying,
    RetryError,
    retry_if_exception,
    stop_after_attempt,
    wait_combine,
    wait_exponential,
    wait_random,
)

from src.schemas.prompt_schema import Prompt, format_prompt, load_prompt
from src.utils.logger import get_logger
from src.utils.models import get_azure_model, get_model_config
from src.utils.parser import validate_json_response, validate_json_response_with_schema

logger = get_logger(__name__)


def _should_retry(e: Exception) -> bool:
    """Determine if an exception should trigger a retry.

    Args:
        e: The exception to check

    Returns:
        True if the exception should trigger a retry, False otherwise
    """
    return hasattr(e, "status_code") and e.status_code in (429, 500)


async def _invoke_with_retry(model: Any, prompt: str) -> Any:
    """Invoke the model with retry logic for rate limits and server errors.

    Args:
        model: The model instance to invoke
        prompt: The prompt to send to the model

    Returns:
        The model response

    Raises:
        RetryError: If all retry attempts fail due to retryable errors (429, 500)
        Exception: The original exception if it's not a retryable error
    """
    try:
        async for attempt in AsyncRetrying(
            retry=retry_if_exception(_should_retry),  # Only retry on specific status codes
            wait=wait_combine(  # Combine exponential backoff with random jitter
                wait_exponential(multiplier=2, min=1, exp_base=3),  # Base 2s * 3^n
                wait_random(0, 5),  # Add 0-3s random jitter
            ),
            stop=stop_after_attempt(6),  # Maximum 6 attempts (5 retries)
        ):
            with attempt:
                try:
                    response = await model.ainvoke(prompt)
                    return response
                except Exception as e:
                    if _should_retry(e):
                        # For retryable errors (429, 500), we raise to trigger retry
                        attempt_num = attempt.retry_state.attempt_number
                        # Only try to get wait time if we haven't exceeded max attempts
                        if attempt_num < 6:  # max attempts
                            try:
                                wait_time = attempt.retry_state.next_action.sleep
                                wait_msg = f", waiting {wait_time:.1f}s"
                            except AttributeError:
                                wait_msg = ""
                        else:
                            wait_msg = ""

                        logger.warning(
                            f"Rate limit or server error (status: {e.status_code}). "
                            f"Attempt {attempt_num}/6{wait_msg}..."
                        )
                        logger.info(f"full error that caused the retry: {e}")

                        raise  # This triggers retry via tenacity's retry mechanism
                    # For non-retryable errors, we raise to exit the retry loop
                    logger.error(f"Non-retryable error occurred: {str(e)}")
                    raise  # This propagates the original exception out of the retry loop
    except RetryError as retry_err:
        # If we've exhausted all retries, raise RetryError with the original exception
        logger.error("All retry attempts failed")
        if retry_err.last_attempt and retry_err.last_attempt.exception():
            raise retry_err.last_attempt.exception() from retry_err
        raise retry_err


async def generate_text(
    formatted_prompt: str,
    model_name: str,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
    disable_streaming: bool = True,
) -> Tuple[str, Any]:
    """Generate text using a model.

    Args:
        formatted_prompt: The formatted prompt text
        model_name: Name of the model to use
        model_config: Configuration for the model
        max_tokens: Maximum number of tokens to generate
        temperature: Temperature for sampling
        reasoning_effort: Optional reasoning effort setting
        disable_streaming: Whether to disable response streaming

    Returns:
        Tuple of (generated text content, full model response)
    """
    # Initialize model with parameters
    model = get_azure_model(
        model_name=model_name,
        disable_streaming=disable_streaming,
        max_tokens=max_tokens,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
    )

    # Run model
    response = await _invoke_with_retry(model, formatted_prompt)

    return response.content, response


async def generate_structured_output(
    formatted_prompt: str,
    model_name: str,
    output_schema: Type[BaseModel],
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
    disable_streaming: bool = True,
) -> Tuple[BaseModel, Any]:
    """Generate structured output using a model.

    Args:
        formatted_prompt: The formatted prompt text
        model_name: Name of the model to use
        model_config: Configuration for the model
        output_schema: Pydantic model for output validation
        max_tokens: Maximum number of tokens to generate
        temperature: Temperature for sampling
        reasoning_effort: Optional reasoning effort setting
        disable_streaming: Whether to disable response streaming

    Returns:
        Tuple of (parsed structured output, full model response)

    Raises:
        ValueError: If structured output parsing fails
    """
    # Initialize model with parameters
    model = get_azure_model(
        model_name=model_name,
        disable_streaming=disable_streaming,
        max_tokens=max_tokens,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
    )

    model_config = get_model_config(model_name)

    # Try structured output if supported by model
    if (
        hasattr(model_config, "supports_structured_output")
        and model_config.supports_structured_output
    ):
        try:
            model_with_schema = model.with_structured_output(output_schema)
            response = await _invoke_with_retry(model_with_schema, formatted_prompt)
            return (
                response,
                "Structured output obtained with Langchain's with_structured_output method. No raw response available.",
            )  # First is already parsed, second is full response
        except Exception as e:
            # Only fall back if error is not about invalid prompt
            error_msg = str(e).lower()
            if "invalid prompt" in error_msg:
                logger.error(f"Invalid prompt error: {e}")
                raise
            logger.warning(f"Structured output failed, falling back to manual parsing: {e}")

    # Fallback to regular invocation and manual parsing
    logger.debug("Using standard invocation with manual parsing")
    response = await _invoke_with_retry(model, formatted_prompt)

    # Parse the response content
    try:
        parsed_content = validate_json_response_with_schema(response.content, output_schema)
        return parsed_content, response
    except Exception as e:
        logger.error(f"Failed to parse response as JSON: {e}")
        raise ValueError(f"Could not parse model response as JSON: {e}")
