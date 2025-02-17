"""Model running functionality."""

from typing import Any, Dict, Optional, Type, Union

from pydantic import BaseModel

from src.utils.logger import get_logger
from src.utils.models import get_azure_model, get_model_config
from src.utils.parser import validate_json_response
from src.utils.prompts import Prompt, format_prompt, load_prompt

logger = get_logger(__name__)


async def run_prompt(
    prompt_name: str,
    prompt_inputs: Dict[str, Any],
    version: Optional[int] = None,
    model_override: Optional[str] = None,
    max_tokens_override: Optional[int] = None,
    temperature_override: Optional[float] = None,
    disable_streaming: bool = True,
) -> Union[str, BaseModel]:
    """Run a prompt with the specified inputs asynchronously.

    Args:
        prompt_name: Path to the prompt directory (e.g. 'llm_as_a_judge/evaluate_exercise')
        prompt_inputs: Dictionary of input variables for the prompt
        version: Optional version number. If not provided, latest version is used
        model_override: Optional model name to override the one specified in the prompt
        max_tokens_override: Optional max tokens to override the one specified in the prompt
        temperature_override: Optional temperature to override the one specified in the prompt
        disable_streaming: Whether to disable response streaming

    Returns:
        Model response as either a string or a validated BaseModel for JSON output
    """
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
            return await model_with_schema.ainvoke(formatted_prompt)
        except Exception as e:
            logger.warning(f"Structured output failed, falling back to manual parsing: {e}")

    # Fallback to regular invocation and manual parsing if needed
    logger.debug("Running model with standard invocation")
    response = await model.ainvoke(formatted_prompt)
    content = response.content

    # Parse JSON response if schema exists
    if output_schema:
        return validate_json_response(content, prompt)

    return content


async def generate_text(
    prompt: Union[str, Prompt],
    user_input: Optional[Dict[str, Any]] = None,
    model_override: Optional[str] = None,
    max_tokens_override: Optional[int] = None,
    temperature_override: Optional[float] = None,
    disable_streaming: bool = True,
) -> Union[str, BaseModel]:
    """Generate text using a prompt asynchronously.

    This is a convenience function that supports both raw prompts and Prompt objects.

    Args:
        prompt: Either a prompt path string or a Prompt object
        user_input: Optional dictionary of input variables for the prompt
        model_override: Optional model name to override the one specified in the prompt
        max_tokens_override: Optional max tokens to override the one specified in the prompt
        temperature_override: Optional temperature to override the one specified in the prompt
        disable_streaming: Whether to disable response streaming

    Returns:
        Model response as either a string or a validated BaseModel for JSON output
    """
    if isinstance(prompt, str):
        return await run_prompt(
            prompt_name=prompt,
            prompt_inputs=user_input or {},
            model_override=model_override,
            max_tokens_override=max_tokens_override,
            temperature_override=temperature_override,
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
                return await model_with_schema.ainvoke(formatted_prompt)
            except Exception as e:
                logger.warning(f"Structured output failed, falling back to manual parsing: {e}")

        # Fallback to regular invocation and manual parsing if needed
        logger.debug("Running model with standard invocation")
        response = await model.ainvoke(formatted_prompt)
        content = response.content

        # Parse JSON response if schema exists
        if output_schema:
            return validate_json_response(content, prompt)

        return content
