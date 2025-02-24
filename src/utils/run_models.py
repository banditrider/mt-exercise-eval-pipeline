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


async def _old_run_prompt(
    prompt_name: str,
    prompt_inputs: Dict[str, Any],
    version: Optional[int] = None,
    model_override: Optional[str] = None,
    max_tokens_override: Optional[int] = None,
    temperature_override: Optional[float] = None,
    reasoning_effort_override: Optional[str] = None,
    disable_streaming: bool = True,
) -> Union[str, BaseModel]:
    """Old version of run_prompt, kept for compatibility."""
    # Load and format prompt
    prompt = load_prompt(prompt_name, version)
    formatted_prompt = format_prompt(prompt, **prompt_inputs)

    # Get model name and configuration
    model_name = model_override or prompt.config.model
    model_config = get_model_config(model_name)
    logger.debug(f"Using model: {model_name}")

    # Get parameters from config or override
    max_tokens = None
    if prompt.config.parameters and prompt.config.parameters.max_tokens:
        max_tokens = prompt.config.parameters.max_tokens
        logger.debug(f"Using max_tokens from prompt config: {max_tokens}")
    if max_tokens_override:
        max_tokens = max_tokens_override
        logger.debug(f"Using max_tokens override: {max_tokens}")

    temperature = None
    if prompt.config.parameters and prompt.config.parameters.temperature:
        temperature = prompt.config.parameters.temperature
        logger.debug(f"Using temperature from prompt config: {temperature}")
    if temperature_override:
        temperature = temperature_override
        logger.debug(f"Using temperature override: {temperature}")

    # Handle reasoning effort parameter
    reasoning_effort = None
    if prompt.config.parameters and prompt.config.parameters.reasoning_effort:
        reasoning_effort = prompt.config.parameters.reasoning_effort
        logger.debug(f"Using reasoning_effort from prompt config: {reasoning_effort}")
    if reasoning_effort_override:
        reasoning_effort = reasoning_effort_override
        logger.debug(f"Using reasoning_effort override: {reasoning_effort}")

    if reasoning_effort and not isinstance(model_config.supports_reasoning_effort_setting, list):
        logger.warning(
            f"Reasoning effort specified but model {model_name} does not support reasoning effort setting. Ignoring."
        )
        reasoning_effort = None
    elif (
        reasoning_effort and reasoning_effort not in model_config.supports_reasoning_effort_setting
    ):
        logger.warning(
            f"Reasoning effort '{reasoning_effort}' not supported by model {model_name}. "
            f"Supported values are {model_config.supports_reasoning_effort_setting}. Ignoring."
        )
        reasoning_effort = None

    # Initialize model
    model = get_azure_model(
        model_name=model_name,
        disable_streaming=disable_streaming,
        max_tokens=max_tokens,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
    )

    # Run model with structured output if supported
    output_schema = prompt.get_output_schema()
    if (
        output_schema
        and hasattr(model_config, "supports_structured_output")
        and model_config.supports_structured_output
    ):
        try:
            logger.debug("Using structured output with model schema")
            model_with_schema = model.with_structured_output(output_schema)
            response = await _invoke_with_retry(model_with_schema, formatted_prompt)
            return response
        except Exception as e:
            # Only fall back if error is not about invalid prompt
            error_msg = str(e).lower()
            if "invalid prompt" in error_msg:
                logger.error(f"Invalid prompt error: {e}")
                raise  # Re-raise the error if it's about invalid prompt
            logger.warning(f"Structured output failed, falling back to manual parsing: {e}")

    # Fallback to regular invocation and manual parsing if needed
    logger.debug("Running model with standard invocation")
    response = await _invoke_with_retry(model, formatted_prompt)
    content = response.content

    # Parse JSON response if schema exists
    if output_schema:
        return validate_json_response(content, prompt)

    return content


async def _old_generate_text(
    prompt: Union[str, Prompt],
    user_input: Optional[Dict[str, Any]] = None,
    model_override: Optional[str] = None,
    max_tokens_override: Optional[int] = None,
    temperature_override: Optional[float] = None,
    reasoning_effort_override: Optional[str] = None,
    disable_streaming: bool = True,
) -> Union[str, BaseModel]:
    """Old version of generate_text, kept for compatibility."""
    if isinstance(prompt, str):
        return await _old_run_prompt(
            prompt_name=prompt,
            prompt_inputs=user_input or {},
            model_override=model_override,
            max_tokens_override=max_tokens_override,
            temperature_override=temperature_override,
            reasoning_effort_override=reasoning_effort_override,
            disable_streaming=disable_streaming,
        )
    else:
        formatted_prompt = format_prompt(prompt, **(user_input or {}))
        model_name = model_override or prompt.config.model
        model_config = get_model_config(model_name)

        # Get parameters from config or override
        max_tokens = None
        if prompt.config.parameters and prompt.config.parameters.max_tokens:
            max_tokens = prompt.config.parameters.max_tokens
        if max_tokens_override:
            max_tokens = max_tokens_override

        temperature = None
        if prompt.config.parameters and prompt.config.parameters.temperature:
            temperature = prompt.config.parameters.temperature
        if temperature_override:
            temperature = temperature_override

        # Initialize model
        model = get_azure_model(
            model_name=model_name,
            disable_streaming=disable_streaming,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        # Run model with structured output if supported
        output_schema = prompt.get_output_schema()
        if (
            output_schema
            and hasattr(model_config, "supports_structured_output")
            and model_config.supports_structured_output
        ):
            try:
                logger.debug("Using structured output with model schema")
                model_with_schema = model.with_structured_output(output_schema)
                response = await _invoke_with_retry(model_with_schema, formatted_prompt)
                return response
            except Exception as e:
                # Only fall back if error is not about invalid prompt
                error_msg = str(e).lower()
                if "invalid prompt" in error_msg:
                    logger.error(f"Invalid prompt error: {e}")
                    raise  # Re-raise the error if it's about invalid prompt
                logger.warning(f"Structured output failed, falling back to manual parsing: {e}")

        # Fallback to regular invocation and manual parsing if needed
        logger.debug("Running model with standard invocation")
        response = await _invoke_with_retry(model, formatted_prompt)
        content = response.content

        # Parse JSON response if schema exists
        if output_schema:
            return validate_json_response(content, prompt)

        return content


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
            return response, response  # First is already parsed, second is full response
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
