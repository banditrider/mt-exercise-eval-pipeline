"""Tests for model running functionality."""

import time
from typing import List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel, Field

from src.utils.logger import get_logger
from src.utils.models import get_available_models, get_azure_model, get_model_config
from src.utils.run_models import generate_text, run_prompt

logger = get_logger(__name__)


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


@pytest.mark.integration
@pytest.mark.asyncio
async def test_structured_chat_models() -> None:
    """Test all chat and reasoning_chat models with structured output.

    This function tests the models' ability to generate structured JSON output
    for exercise evaluation using both manual JSON parsing and the built-in
    with_structured_output method.
    """
    example_exercise = """Write a function that calculates the factorial of a number recursively."""
    example_solution = """def factorial(n):
    return 1 if n <= 1 else n * factorial(n-1)"""

    # Load the test prompt
    prompt_name = "llm_as_a_judge/examples"
    version = 2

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

        try:
            # Run the prompt with the model
            start_time = time.time()
            response = await run_prompt(
                prompt_name=prompt_name,
                prompt_inputs={
                    "exercise": example_exercise,
                    "solution": example_solution,
                },
                version=version,
                model_override=model_name,
                temperature_override=0.3 if model_config.supports_temperature_setting else None,
            )
            end_time = time.time()
            latency = round((end_time - start_time) * 1000)

            # The response will be either a string or a BaseModel depending on
            # whether structured output was used
            if isinstance(response, BaseModel):
                parsed = response
                approach = "built-in with_structured_output"
            else:
                # Manual parsing was used and validation already done
                parsed = response
                approach = "manual json parsing"

            results.append(
                {
                    "model": model_name,
                    "approach": approach,
                    "status": "Success",
                    "latency": latency,
                    "output": parsed.model_dump() if isinstance(parsed, BaseModel) else parsed,
                }
            )
            logger.info(f"✓ Success - Latency: {latency}ms")
            if isinstance(parsed, BaseModel):
                logger.info(f"Score: {parsed.score}/10")
                logger.info(f"Feedback: {parsed.feedback}")
                if hasattr(parsed, "errors") and parsed.errors:
                    logger.info(f"Errors: {parsed.errors}")
                if hasattr(parsed, "suggestions") and parsed.suggestions:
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
                    "approach": "unknown",
                    "status": "Failed",
                    "error": error_msg,
                }
            )

    logger.info("\nSummary:")
    logger.info("-" * 50)
    success_count = sum(1 for r in results if r["status"] == "Success")
    total_tests = len(results)
    logger.info(f"Tested {len(available_models)} models")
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


@pytest.mark.integration
@pytest.mark.asyncio
async def test_model_basic_chat() -> None:
    """Test basic chat functionality for all chat models."""
    test_prompt = "Hey, this is a test message, give me a short response."
    available_models = get_available_models()
    chat_model_types = {"chat", "reasoning_chat"}

    results = []
    for model_name in available_models:
        model_config = get_model_config(model_name)

        # Skip if not a chat model
        if model_config.model_type not in chat_model_types:
            logger.debug(f"Skipping {model_name} (type: {model_config.model_type})")
            continue

        try:
            logger.info(f"\nTesting {model_name}...")
            model = get_azure_model(model_name)

            start_time = time.time()
            response = await model.ainvoke(test_prompt)
            content = response.content
            end_time = time.time()
            latency = round((end_time - start_time) * 1000)

            results.append(
                {
                    "model": model_name,
                    "status": "Success",
                    "latency": latency,
                    "response": content,
                }
            )
            logger.info(f"Response: {content}")
            logger.info(f"Latency: {latency}ms")

        except Exception as e:
            logger.error(f"Error testing {model_name}: {str(e)}")
            results.append({"model": model_name, "status": "Failed", "error": str(e)})

    # Verify results
    success_count = sum(1 for r in results if r["status"] == "Success")
    assert success_count > 0, "No models succeeded in basic chat test"

    # Log summary
    logger.info("\nSummary:")
    logger.info("-" * 50)
    for result in results:
        if result["status"] == "Success":
            logger.info(f"{result['model']}: {result['latency']}ms")
        else:
            logger.info(f"{result['model']}: Failed - {result['error']}")
