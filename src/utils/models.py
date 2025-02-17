"""
Utility functions for working with various Azure OpenAI models.
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

import yaml
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from pydantic import BaseModel, Field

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

        # Add max_tokens if provided and supported
        if max_tokens is not None:
            if model_config.supports_max_tokens:
                if model_config.max_tokens_param_location == "directly_in_model_call":
                    model_kwargs["max_tokens"] = max_tokens
                elif model_config.max_tokens_param_location == "model_kwargs":
                    model_kwargs["model_kwargs"] = {"max_completion_tokens": max_tokens}
            else:
                logger.warning(
                    f"Model {model_name} does not support max tokens setting, ignoring value: {max_tokens}"
                )

        # Add temperature only if supported and provided
        if temperature is not None:
            if model_config.supports_temperature_setting:
                model_kwargs["temperature"] = float(temperature)
            else:
                # Only warn if user specified a non-default temperature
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


async def test_model(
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
            response = model.ainvoke(test_prompt)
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


async def test_all_models(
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

        results.append(await test_model(model_name, test_prompt, reasoning_effort))

    print("\nSummary:")
    print("-" * 50)
    for result in results:
        if result["status"] == "Success":
            print(f"{result['model']}: {result['latency']}ms")
        else:
            print(f"{result['model']}: Failed - {result['error']}")

    print("\nTesting completed!")


async def test_all_models_chat() -> None:
    """Test all chat and reasoning_chat models."""
    await test_all_models(model_types={"chat", "reasoning_chat"})


class SimpleTestOutput(BaseModel):
    """Simple schema for testing structured output."""

    message: str = Field(description="A test message")
    success: bool = Field(description="Whether the test was successful")
    timestamp: float = Field(description="Unix timestamp of when the test was run")


class ExerciseEvalOutput(BaseModel):
    """Schema for exercise evaluation output."""

    score: float = Field(description="Score from 0-10")
    feedback: str = Field(description="Detailed feedback about the solution")
    errors: List[str] = Field(description="List of identified errors", default_factory=list)
    suggestions: List[str] = Field(
        description="List of improvement suggestions", default_factory=list
    )


async def test_structured_chat_models() -> None:
    """Test all chat and reasoning_chat models with structured output.

    This function tests the models' ability to generate structured JSON output
    for exercise evaluation using both manual JSON parsing and the built-in
    with_structured_output method.
    """
    example_exercise = """Write a function that calculates the factorial of a number recursively."""
    example_solution = """def factorial(n):
    return 1 if n <= 1 else n * factorial(n-1)"""

    # Prompt with schema specification for manual parsing
    manual_prompt = """Evaluate the following coding exercise solution and respond with a JSON object.

Exercise:
{exercise}

Solution:
{solution}

Respond with a JSON object in this exact format:
{{
    "score": 8.5,
    "feedback": "Detailed feedback about the implementation",
    "errors": ["Error 1", "Error 2"],
    "suggestions": ["Suggestion 1", "Suggestion 2"]
}}

Make sure to include a score between 0 and 10, detailed feedback, and lists of errors and suggestions if any."""

    # Prompt without schema specification for with_structured_output
    structured_prompt = """Evaluate the following coding exercise solution:

    Exercise:
    {exercise}

    Solution:
    {solution}

    Provide a thorough evaluation including a score, feedback, errors, and suggestions for improvement."""

    available_models = get_available_models()
    chat_model_types = {"chat", "reasoning_chat"}

    logger.info("Testing structured output for exercise evaluation...")
    logger.info("-" * 50)

    results = []
    for model_name in available_models:
        model_config = get_model_config(model_name)

        # Skip if not a chat model
        if model_config.model_type not in chat_model_types:
            logger.debug(f"Skipping {model_name} (type: {model_config.model_type})")
            continue

        logger.info(f"\nTesting {model_name}...")

        # Test both approaches for each model
        for test_type, prompt in [
            ("manual json parsing", manual_prompt),
            ("built-in with_structured_output", structured_prompt),
        ]:
            logger.info(f"\nTesting approach: {test_type}")
            try:
                model = get_azure_model(model_name, temperature=0.3)

                # Format the prompt with our example
                formatted_prompt = prompt.format(
                    exercise=example_exercise, solution=example_solution
                )

                start_time = time.time()

                if test_type == "built-in with_structured_output":
                    try:
                        # Use the built-in structured output
                        model_with_schema = model.with_structured_output(ExerciseEvalOutput)
                        result = await model_with_schema.ainvoke(formatted_prompt)
                        parsed = result  # Already in the correct format
                    except Exception as struct_err:
                        # Capture specific structured output errors
                        raise ValueError(f"Structured output not supported: {str(struct_err)}")
                else:
                    # Manual JSON parsing approach
                    response = await model.ainvoke(formatted_prompt)
                    content = response.content

                    # Extract JSON if it's in a code block
                    if "```json" in content:
                        start = content.find("```json") + 7
                        end = content.find("```", start)
                        if end == -1:
                            end = len(content)
                        content = content[start:end].strip()
                    elif "```" in content:
                        start = content.find("```") + 3
                        end = content.find("```", start)
                        if end == -1:
                            end = len(content)
                        content = content[start:end].strip()

                    # Parse and validate
                    parsed = ExerciseEvalOutput.model_validate_json(content)

                end_time = time.time()
                latency = round((end_time - start_time) * 1000)

                results.append(
                    {
                        "model": model_name,
                        "approach": test_type,
                        "status": "Success",
                        "latency": latency,
                        "output": parsed.model_dump(),
                    }
                )
                logger.info(f"✓ Success - Latency: {latency}ms")
                logger.info(f"Score: {parsed.score}/10")
                logger.info(f"Feedback: {parsed.feedback}")
                if parsed.errors:
                    logger.info(f"Errors: {parsed.errors}")
                if parsed.suggestions:
                    logger.info(f"Suggestions: {parsed.suggestions}")

            except Exception as e:
                error_msg = str(e)
                if "Structured output not supported" in error_msg:
                    logger.error("✗ Failed - Structured output not supported")
                else:
                    logger.error("✗ Failed")
                results.append(
                    {
                        "model": model_name,
                        "approach": test_type,
                        "status": "Failed",
                        "error": error_msg,
                    }
                )

    logger.info("\nSummary:")
    logger.info("-" * 50)
    success_count = sum(1 for r in results if r["status"] == "Success")
    total_tests = len(results)
    logger.info(f"Tested {len(available_models)} models with 2 approaches each")
    logger.info(f"Total tests: {total_tests}")
    logger.info(f"Successful: {success_count}")
    logger.info(f"Failed: {total_tests - success_count}")

    # Group results by model for clearer reporting
    for model_name in available_models:
        model_results = [r for r in results if r["model"] == model_name]
        if model_results:
            logger.info(f"\n{model_name}:")
            for result in model_results:
                status_symbol = "✓" if result["status"] == "Success" else "✗"
                if result["status"] == "Success":
                    logger.info(f"  {status_symbol} {result['approach']}: {result['latency']}ms")
                else:
                    logger.info(
                        f"  {status_symbol} {result['approach']}: Failed - {result['error']}"
                    )


if __name__ == "__main__":
    # Test structured output
    import asyncio

    asyncio.run(test_structured_chat_models())
