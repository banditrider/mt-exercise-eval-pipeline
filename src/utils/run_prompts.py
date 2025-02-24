"""Prompt loading and management functionality."""

import glob
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from pydantic import BaseModel  # type: ignore

from src.schemas.prompt_schema import format_prompt, load_prompt
from src.utils.logger import get_logger
from src.utils.run_models import generate_structured_output, generate_text

logger = get_logger(__name__)


async def run_prompt(
    prompt_name: str,
    prompt_inputs: Dict[str, Any],
    version: Optional[int] = None,
    model_override: Optional[str] = None,
    max_tokens_override: Optional[int] = None,
    temperature_override: Optional[float] = None,
    reasoning_effort_override: Optional[str] = None,
    disable_streaming: bool = True,
) -> Tuple[Union[str, BaseModel], Any, str]:
    """Run a prompt with the specified inputs asynchronously."""
    # Load and format prompt
    prompt = load_prompt(prompt_name, version)
    formatted_prompt = format_prompt(prompt, **prompt_inputs)

    # Get model name
    model_name = model_override or prompt.config.model

    # Get output schema
    output_schema = prompt.get_output_schema()

    # Call appropriate generate function
    if output_schema:
        result, raw_response = await generate_structured_output(
            formatted_prompt=formatted_prompt,
            model_name=model_name,
            output_schema=output_schema,
            max_tokens=max_tokens_override,
            temperature=temperature_override,
            reasoning_effort=reasoning_effort_override,
            disable_streaming=disable_streaming,
        )
    else:
        result, raw_response = await generate_text(
            formatted_prompt=formatted_prompt,
            model_name=model_name,
            max_tokens=max_tokens_override,
            temperature=temperature_override,
            reasoning_effort=reasoning_effort_override,
            disable_streaming=disable_streaming,
        )

    return result, raw_response, formatted_prompt
