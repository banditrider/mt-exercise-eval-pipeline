"""Prompt loading and management functionality."""

import glob
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from pydantic import BaseModel, Field, ValidationInfo, field_validator

from src.utils.logger import get_logger
from src.utils.paths import get_prompts_dir

logger = get_logger(__name__)


class PromptParameters(BaseModel):
    """Model for prompt parameters."""

    max_tokens: Optional[int] = None
    temperature: Optional[float] = None


class InputSchema(BaseModel):
    """Model for input schema specification."""

    schema: Dict[str, str]


class OutputSchema(BaseModel):
    """Model for output schema specification."""

    format: str
    schema: Optional[Dict[str, str]] = None

    @field_validator("schema")
    @classmethod
    def validate_json_schema(
        cls, v: Optional[Dict[str, str]], info: ValidationInfo
    ) -> Optional[Dict[str, str]]:
        """Validate that JSON schema is properly formatted."""
        if not v or info.data.get("format") != "json":
            return v

        # Check each field follows format: type[, description]
        for field, type_desc in v.items():
            if not re.match(r"^[a-zA-Z\[\]]+(?:, .+)?$", type_desc):
                raise ValueError(
                    f"Invalid JSON schema for field {field}: {type_desc}. "
                    "Expected format: 'type[, description]'"
                )
        return v

    def parse_json_schema(self) -> Dict[str, Dict[str, Any]]:
        """Parse the JSON schema into a structured format.

        Returns:
            Dictionary mapping field names to their properties:
            {
                "field_name": {
                    "type": str,
                    "required": bool,
                    "description": Optional[str]
                }
            }
        """
        if not self.schema or self.format != "json":
            return {}

        schema = {}
        for field_name, type_desc in self.schema.items():
            # Split into type and description
            parts = type_desc.split(",", 1)
            field_type = parts[0].strip()
            description = parts[1].strip() if len(parts) > 1 else None

            # Check if field is optional
            required = not field_name.endswith("?")
            if not required:
                field_name = field_name[:-1]

            schema[field_name] = {
                "type": field_type,
                "required": required,
                "description": description,
            }

        return schema


class PromptConfig(BaseModel):
    """Model for prompt configuration in frontmatter."""

    model: str
    input: InputSchema
    output: Optional[OutputSchema] = None
    parameters: Optional[PromptParameters] = None


class Prompt(BaseModel):
    """Model for prompt template files with frontmatter configuration."""

    config: PromptConfig
    template: str


def parse_prompt_file(content: str) -> Prompt:
    """Parse a prompt file with frontmatter configuration.

    Args:
        content: Raw file content

    Returns:
        Parsed prompt
    """
    # Split frontmatter and template
    parts = content.split("---\n")
    if len(parts) < 3:
        raise ValueError("Invalid prompt file format. Expected frontmatter between '---' markers.")

    # Parse frontmatter (YAML config)
    config = yaml.safe_load(parts[1])

    # Get template (everything after second ---)
    template = "---\n".join(parts[2:]).strip()

    return Prompt(config=PromptConfig(**config), template=template)


def get_prompt_path(prompt_name: str, version: Optional[int] = None) -> Path:
    """Get the path to a prompt file.

    Args:
        prompt_name: Path to the prompt directory (e.g. 'llm_as_a_judge/evaluate_exercise')
        version: Optional version number. If not provided, latest version is used.

    Returns:
        Path to the prompt file

    Raises:
        FileNotFoundError: If no prompt files are found
        ValueError: If version is specified but not found
    """
    prompt_dir = get_prompts_dir() / prompt_name
    if not prompt_dir.exists():
        raise FileNotFoundError(f"Prompt directory not found: {prompt_dir}")

    # Get all version files
    version_files = glob.glob(str(prompt_dir / "v*.prompt"))
    if not version_files:
        raise FileNotFoundError(f"No prompt versions found in {prompt_dir}")

    if version is not None:
        # Look for specific version
        version_file = prompt_dir / f"v{version:03d}.prompt"
        if not version_file.exists():
            raise ValueError(f"Version {version} not found for prompt {prompt_name}")
        return version_file

    # Get latest version
    latest_version = max(int(os.path.splitext(os.path.basename(f))[0][1:]) for f in version_files)
    return prompt_dir / f"v{latest_version:03d}.prompt"


def load_prompt(prompt_name: str, version: Optional[int] = None) -> Prompt:
    """Load a prompt from a file.

    Args:
        prompt_name: Path to the prompt directory (e.g. 'llm_as_a_judge/evaluate_exercise')
        version: Optional version number. If not provided, latest version is used.

    Returns:
        Loaded prompt
    """
    prompt_path = get_prompt_path(prompt_name, version)
    logger.debug(f"Loading prompt from {prompt_path}")

    with open(prompt_path, "r") as f:
        content = f.read()

    return parse_prompt_file(content)


def format_prompt(prompt: Prompt, **kwargs: Any) -> str:
    """Format a prompt template with the given variables.

    Args:
        prompt: Prompt template
        **kwargs: Variables to format the template with

    Returns:
        Formatted prompt string

    Raises:
        ValueError: If required variables are missing
    """
    # Get required variables from input schema
    required_vars = set(prompt.config.input.schema.keys())

    missing_vars = required_vars - set(kwargs.keys())
    if missing_vars:
        raise ValueError(f"Missing required variables: {missing_vars}")

    extra_vars = set(kwargs.keys()) - required_vars
    if extra_vars:
        logger.warning(f"Extra variables provided but not used in template: {extra_vars}")

    # Replace {{var}} with {var} for Python string formatting
    template = prompt.template.replace("{{", "{").replace("}}", "}")
    return template.format(**kwargs)
