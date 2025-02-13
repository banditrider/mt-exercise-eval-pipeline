"""
Utility functions for working with various Azure OpenAI models.
"""

import time
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Union

import yaml
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

from src.config import config
from src.utils.logger import get_logger

# Set up logging
logger = get_logger(__name__)

SupportedModelType = Literal["chat", "embedding", "image", "reasoning_chat"]
SupportedApiProvider = Literal["azure_openai"]

SUPPORTED_MODEL_TYPES: set[str] = {"chat", "embedding", "image", "reasoning_chat"}
SUPPORTED_API_PROVIDERS: set[str] = {"azure_openai"}


def get_available_models() -> list[str]:
    """Get list of available model names from config."""
    return list(config.models.available_models.keys())


def get_model_config(model_name: str) -> Any:
    """Get the configuration for a specific model."""
    if not hasattr(config.models.available_models, model_name):
        raise ValueError(f"Model {model_name} not found in configuration")

    model_config = getattr(config.models.available_models, model_name)

    # Check if model type and API provider are supported
    if model_config.model_type not in SUPPORTED_MODEL_TYPES:
        logger.warning(f"Unsupported model type: {model_config.model_type} for model {model_name}")

    if model_config.api_provider not in SUPPORTED_API_PROVIDERS:
        logger.warning(
            f"Unsupported API provider: {model_config.api_provider} for model {model_name}"
        )

    return model_config


def get_api_config(provider: str) -> Any:
    """Get the API configuration for a specific provider."""
    if not hasattr(config.apis, provider):
        raise ValueError(f"API provider {provider} not found in configuration")

    return getattr(config.apis, provider)


def get_azure_model(
    model_name: str,
    temperature: float = 0.7,
    disable_streaming: bool = True,
    reasoning_effort: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> Union[AzureChatOpenAI, AzureOpenAIEmbeddings]:
    """
    Create an Azure OpenAI model instance for the specified model.

    Args:
        model_name: Name of the model from config.yaml's available_models
        temperature: Temperature for model responses (only for models that support it)
        disable_streaming: Whether to disable response streaming (only for models that support it)
        reasoning_effort: Reasoning effort setting (only for reasoning models that support it)
        max_tokens: Maximum number of tokens to generate (only for models that support it)

    Returns:
        AzureChatOpenAI or AzureOpenAIEmbeddings instance configured for the specified model
    """
    model_config = get_model_config(model_name)
    api_config = get_api_config(model_config.api_provider)

    logger.debug(f"Creating model {model_name} with deployment {model_config.deployment_name}")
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
        model_kwargs: Dict[str, Any] = {}

        # Add max_tokens if provided
        if max_tokens is not None:
            model_kwargs["max_tokens"] = max_tokens

        # Add temperature only if supported
        if model_config.supports_temperature_setting:
            model_kwargs["temperature"] = float(temperature)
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
                model_kwargs["reasoning_effort"] = float(reasoning_effort)
            else:
                logger.warning(
                    f"Model {model_name} does not support reasoning effort setting, ignoring value: {reasoning_effort}"
                )

        return AzureChatOpenAI(
            api_key=api_config.key,
            azure_deployment=model_config.deployment_name,
            azure_endpoint=api_config.base_url,
            api_version=model_config.api_version,
            request_timeout=int(api_config.timeout),
            **model_kwargs,
        )
    else:
        raise ValueError(f"Unsupported model type: {model_config.model_type}")


def test_model(
    model_name: str,
    test_prompt: str = "Hey, this is a test message, give me a short response.",
    reasoning_effort: Optional[float] = None,
) -> Dict[str, Any]:
    """Test a single model and return the result."""
    try:
        print(f"\nTesting {model_name}...")
        model_config = get_model_config(model_name)
        model = get_azure_model(model_name, reasoning_effort=reasoning_effort)

        start_time = time.time()
        if model_config.model_type == "embedding":
            response = model.embed_query(test_prompt)
            content = f"Embedding vector of size {len(response)}"
        else:
            response = model.invoke(test_prompt)
            content = response.content

        end_time = time.time()
        latency = round((end_time - start_time) * 1000)  # Convert to milliseconds

        result = {"model": model_name, "status": "Success", "latency": latency, "response": content}
        print(f"Response: {content}")
        print(f"Latency: {latency}ms")

    except Exception as e:
        logger.exception(f"Error testing {model_name}")
        result = {"model": model_name, "status": "Failed", "error": str(e)}
        print(f"Error testing {model_name}: {str(e)}")

    return result


def test_all_models(
    test_prompt: str = "Hey, this is a test message, give me a short response.",
    reasoning_effort: Optional[float] = None,
    model_types: Optional[set[str]] = None,
) -> None:
    """
    Test all available models with a simple request and measure latency.

    Args:
        test_prompt: The prompt to test with each model
        reasoning_effort: Optional reasoning effort setting for reasoning models
        model_types: Optional set of model types to test (e.g., {"chat", "reasoning_chat"}).
                    If None, all models will be tested.
    """
    available_models = get_available_models()

    print("Testing models...")
    print("-" * 50)

    results = []
    for model_name in available_models:
        model_config = get_model_config(model_name)

        # Skip if model type doesn't match filter
        if model_types is not None and model_config.model_type not in model_types:
            logger.debug(f"Skipping {model_name} (type: {model_config.model_type})")
            continue

        results.append(test_model(model_name, test_prompt, reasoning_effort))

    print("\nSummary:")
    print("-" * 50)
    for result in results:
        if result["status"] == "Success":
            print(f"{result['model']}: {result['latency']}ms")
        else:
            print(f"{result['model']}: Failed - {result['error']}")

    print("\nTesting completed!")


def test_all_models_chat() -> None:
    """Test all chat and reasoning_chat models."""
    test_all_models(model_types={"chat", "reasoning_chat"})


if __name__ == "__main__":
    # Test only chat and reasoning_chat models
    test_all_models_chat()
