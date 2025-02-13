from typing import Optional, Union

from azure.ai.openai import AzureChatOpenAI, AzureOpenAIEmbeddings

from src.exercise_eval.utils.config import get_api_config, get_model_config
from src.exercise_eval.utils.logger import logger


def get_azure_model(
    model_name: str,
    temperature: float = 0.7,
    disable_streaming: bool = True,
    reasoning_effort: Optional[float] = None,
) -> Union[AzureChatOpenAI, AzureOpenAIEmbeddings]:
    """
    Create an Azure OpenAI model instance for the specified model.

    Args:
        model_name: Name of the model from config.yaml's available_models
        temperature: Temperature for model responses (only for models that support it)
        disable_streaming: Whether to disable response streaming (only for models that support it)
        reasoning_effort: Reasoning effort setting (only for reasoning models that support it)

    Returns:
        AzureChatOpenAI or AzureOpenAIEmbeddings instance configured for the specified model
    """
    model_config = get_model_config(model_name)
    api_config = get_api_config(model_config.api_provider)

    logger.info(f"Creating model {model_name} with deployment {model_config.deployment_name}")
    logger.debug(f"API Version: {model_config.api_version}")
    logger.debug(f"Model Type: {model_config.model_type}")
    logger.debug(f"API Provider: {model_config.api_provider}")
    logger.debug(f"Location: {model_config.location}")
    logger.debug(f"Supports Streaming: {model_config.supports_streaming}")
    logger.debug(f"Supports Temperature Setting: {model_config.supports_temperature_setting}")
    if model_config.model_type == "reasoning_chat":
        logger.debug(
            f"Supports Reasoning Effort Setting: {model_config.supports_reasoning_effort_setting}"
        )
    logger.debug(f"Endpoint: {api_config.base_url}")
    logger.debug(f"API Key present: {'Yes' if api_config.key else 'No'}")

    if model_config.api_provider != "azure_openai":
        raise ValueError(f"Unsupported API provider: {model_config.api_provider}")

    if model_config.model_type == "embedding":
        return AzureOpenAIEmbeddings(
            azure_deployment=model_config.deployment_name,
            openai_api_version=model_config.api_version,
            azure_endpoint=api_config.base_url,
            api_key=api_config.key,
        )
    elif model_config.model_type == "image":
        logger.warning(f"Image model {model_name} is not supported for testing")
        raise ValueError(f"Image model {model_name} is not supported for testing")
    elif model_config.model_type in ("chat", "reasoning_chat"):
        # Build model kwargs based on supported features
        model_kwargs = {}

        # Add temperature only if supported
        if model_config.supports_temperature_setting:
            model_kwargs["temperature"] = temperature
        elif temperature != 0.7:  # Only warn if user specified a non-default temperature
            logger.warning(
                f"Model {model_name} does not support temperature setting, ignoring value: {temperature}"
            )

        # Handle streaming settings
        if not model_config.supports_streaming and not disable_streaming:
            disable_streaming = True
            logger.warning(
                f"Model {model_name} does not support streaming, forcing disable_streaming=True"
            )
        model_kwargs["disable_streaming"] = disable_streaming

        # Add reasoning effort if supported and provided
        if model_config.model_type == "reasoning_chat" and reasoning_effort is not None:
            if model_config.supports_reasoning_effort_setting:
                model_kwargs["reasoning_effort"] = reasoning_effort
            else:
                logger.warning(
                    f"Model {model_name} does not support reasoning effort setting, ignoring value: {reasoning_effort}"
                )

        return AzureChatOpenAI(
            api_key=api_config.key,
            azure_deployment=model_config.deployment_name,
            azure_endpoint=api_config.base_url,
            api_version=model_config.api_version,
            request_timeout=api_config.timeout,
            **model_kwargs,
        )
    else:
        raise ValueError(f"Unsupported model type: {model_config.model_type}")
