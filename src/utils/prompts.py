"""Prompt loading and management functionality."""

import glob
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, TypeVar, Union, cast

import yaml
from pydantic import (
    BaseModel,
    Field,
    ValidationError,
    ValidationInfo,
    create_model,
    field_validator,
)

from src.utils.logger import get_logger
from src.utils.paths import get_prompts_dir

logger = get_logger(__name__)


class SchemaFieldDefinition(BaseModel):
    """Definition of a schema field."""

    field_type: str
    required: bool = True
    description: Optional[str] = None


class BaseSchemaDefinition(BaseModel):
    """Base class for schema definitions."""

    field_definitions: Dict[str, SchemaFieldDefinition] = Field(default_factory=dict)

    @classmethod
    def from_yaml_schema(cls, schema_dict: Dict[str, str]) -> "BaseSchemaDefinition":
        """Create schema definition from YAML schema dictionary."""
        fields = {}
        for field_name, type_desc in schema_dict.items():
            # Handle optional fields
            required = not field_name.endswith("?")
            clean_name = field_name.rstrip("?")

            # Split type and description
            parts = type_desc.split(",", 1)
            field_type = parts[0].strip()
            description = parts[1].strip() if len(parts) > 1 else None

            fields[clean_name] = SchemaFieldDefinition(
                field_type=field_type, required=required, description=description
            )
        return cls(field_definitions=fields)


class InputSchemaDefinition(BaseSchemaDefinition):
    """Input schema that enforces flat structure."""

    @field_validator("field_definitions")
    def validate_flat_structure(
        cls, v: Dict[str, SchemaFieldDefinition]
    ) -> Dict[str, SchemaFieldDefinition]:
        for field_name, field in v.items():
            if "." in field_name or "." in field.field_type or "object" in field.field_type:
                raise ValueError("Input schema must be flat - nested structures not allowed")
        return v


class OutputSchemaDefinition(BaseModel):
    """Output schema that allows nested structures for JSON format."""

    format: str
    field_definitions: Optional[Dict[str, SchemaFieldDefinition]] = None

    @field_validator("field_definitions")
    def validate_json_schema(
        cls, v: Optional[Dict[str, SchemaFieldDefinition]], info: ValidationInfo
    ) -> Optional[Dict[str, SchemaFieldDefinition]]:
        """Validate the schema for JSON format output."""
        if not v or info.data.get("format") != "json":
            return v

        # For JSON format, validate that all field definitions are valid
        for field_name, _field_def in (v or {}).items():
            if "." in field_name and not all(part.isidentifier() for part in field_name.split(".")):
                raise ValueError(f"Invalid nested field name: {field_name}")
        return v


def _convert_type(type_str: str) -> Type[Any]:
    """Convert schema type string to Python type."""
    type_mapping: Dict[str, Type[Any]] = {
        "string": str,
        "number": float,
        "integer": int,
        "boolean": bool,
        "object": dict,
    }

    if type_str.endswith("[]"):
        item_type = type_mapping.get(type_str[:-2], str)
        return List[item_type]  # type: ignore
    return type_mapping.get(type_str, Any)  # type: ignore


def create_schema_model(
    schema: Dict[str, SchemaFieldDefinition], name: str = "DynamicSchema"
) -> Type[BaseModel]:
    """Creates a Pydantic model from schema definition.

    Handles both flat and nested structures. For field names should use dot notation
    (e.g., "user.name" creates a nested model with a "name" field under "user").
    """
    # First pass: collect all nested structures
    nested_models: Dict[str, Dict[str, Any]] = {}
    flat_fields: Dict[str, Any] = {}

    for field_name, field_spec in schema.items():
        if "." in field_name:
            # Handle nested field
            parts = field_name.split(".")
            current_dict = nested_models

            # Build up the nested structure
            for part in parts[:-1]:
                if part not in current_dict:
                    current_dict[part] = {}
                current_dict = current_dict[part]

            # Add the final field
            field_type = _convert_type(field_spec.field_type)
            if not field_spec.required:
                field_type = Optional[field_type]
                current_dict[parts[-1]] = (
                    field_type,
                    Field(description=field_spec.description, default=None, exclude=True),
                )
            else:
                current_dict[parts[-1]] = (field_type, Field(description=field_spec.description))
        else:
            # Handle flat field
            field_type = _convert_type(field_spec.field_type)
            if not field_spec.required:
                field_type = Optional[field_type]
                flat_fields[field_name] = (
                    field_type,
                    Field(description=field_spec.description, default=None, exclude=True),
                )
            else:
                flat_fields[field_name] = (field_type, Field(description=field_spec.description))

    # Second pass: create nested models bottom-up
    def create_nested_models(prefix: str, struct: Dict[str, Any]) -> Dict[str, Any]:
        """Recursively create nested models."""
        fields = {}
        for key, value in struct.items():
            if isinstance(value, dict):
                # This is a nested structure, create a model for it
                nested_name = f"{prefix}{key.title()}Model"
                nested_fields = create_nested_models(f"{prefix}{key.title()}", value)
                nested_model = create_model(nested_name, **nested_fields)
                fields[key] = (nested_model, Field())
            else:
                # This is a field specification
                fields[key] = value
        return fields

    # Create all nested models and combine with flat fields
    all_fields = flat_fields.copy()
    for key, struct in nested_models.items():
        nested_name = f"{name}{key.title()}Model"
        nested_fields = create_nested_models(f"{name}{key.title()}", struct)
        nested_model = create_model(nested_name, **nested_fields)
        all_fields[key] = (nested_model, Field())

    # Create and return the final model
    model = create_model(name, **all_fields)

    # Add model config
    model.model_config = {
        "extra": "forbid",
        "validate_assignment": True,
        "validate_default": True,
        "populate_by_name": True,
        "use_enum_values": True,
        "from_attributes": True,
        "strict": True,
        "exclude_unset": True,
        "exclude_defaults": True,
        "exclude_none": True,
    }

    # Add custom constructor
    def model_construct(*args: Any, **kwargs: Any) -> Any:
        # Check for missing required fields
        required_fields = {name for name, field in schema.items() if field.required}
        missing_fields = required_fields - set(kwargs.keys())
        if missing_fields:
            errors = []
            for field in missing_fields:
                errors.append(
                    {"type": "missing", "loc": (field,), "msg": "Field required", "input": kwargs}
                )
            raise ValidationError.from_exception_data("ValidationError", errors)

        # Remove None values from kwargs
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        return super(model, model).model_construct(*args, **kwargs)

    model.model_construct = classmethod(model_construct)

    return model


class PromptParameters(BaseModel):
    """Model for prompt parameters."""

    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    reasoning_effort: Optional[str] = (
        None  # Supported values depend on the model as configured in config.yaml
    )


class PromptConfig(BaseModel):
    """Model for prompt configuration in frontmatter."""

    model: str
    input_schema: InputSchemaDefinition
    output_schema: Optional[OutputSchemaDefinition] = None
    parameters: Optional[PromptParameters] = None


class Prompt(BaseModel):
    """Model for prompt template files with frontmatter configuration."""

    config: PromptConfig
    template: str

    def create_input_model(self) -> Type[BaseModel]:
        """Create a Pydantic model for input validation."""
        return create_schema_model(self.config.input_schema.field_definitions, name="InputModel")

    def create_output_model(self) -> Optional[Type[BaseModel]]:
        """Create a Pydantic model for output validation."""
        if not self.config.output_schema or not self.config.output_schema.field_definitions:
            return None
        return create_schema_model(self.config.output_schema.field_definitions, name="OutputModel")

    def get_output_schema(self) -> Optional[Type[BaseModel]]:
        """Get the output schema as a Pydantic model if JSON output is configured.

        Returns:
            Optional[Type[BaseModel]]: The Pydantic model for output validation if JSON output
            is configured, None otherwise.
        """
        if (
            not self.config.output_schema
            or self.config.output_schema.format != "json"
            or not self.config.output_schema.field_definitions
        ):
            return None
        return create_schema_model(self.config.output_schema.field_definitions, name="OutputModel")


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

    # Convert input schema
    if "input_schema" in config:
        config["input_schema"] = InputSchemaDefinition.from_yaml_schema(config["input_schema"])
    elif "input" in config and "schema" in config["input"]:
        config["input_schema"] = InputSchemaDefinition.from_yaml_schema(config["input"]["schema"])
        del config["input"]

    # Convert output schema
    if "output_schema" in config:
        output_format = config["output_schema"]["format"]
        output_schema = config["output_schema"].get("schema") or config["output_schema"].get(
            "field_definitions"
        )
        if output_schema:
            # Convert schema to field definitions
            field_definitions = {}
            if isinstance(output_schema, dict):
                if "properties" in output_schema:
                    # Handle JSON Schema format
                    for field_name, field_info in output_schema["properties"].items():
                        field_type = field_info.get("type", "string")
                        if field_type == "array" and "items" in field_info:
                            field_type = f"{field_info['items'].get('type', 'string')}[]"
                        description = field_info.get("description")
                        required = field_name in output_schema.get("required", [])
                        field_definitions[field_name] = SchemaFieldDefinition(
                            field_type=field_type,
                            required=required,
                            description=description,
                        )
                else:
                    # Handle simple key-value format
                    for field_name, type_desc in output_schema.items():
                        # Handle optional fields
                        required = not field_name.endswith("?")
                        clean_name = field_name.rstrip("?")

                        # Split type and description
                        parts = type_desc.split(",", 1)
                        field_type = parts[0].strip()
                        description = parts[1].strip() if len(parts) > 1 else None

                        field_definitions[clean_name] = SchemaFieldDefinition(
                            field_type=field_type,
                            required=required,
                            description=description,
                        )
            config["output_schema"] = OutputSchemaDefinition(
                format=output_format,
                field_definitions=field_definitions,
            )
        else:
            config["output_schema"] = OutputSchemaDefinition(format=output_format)
    elif "output" in config:
        output_format = config["output"]["format"]
        output_schema = config["output"].get("schema")
        if output_schema:
            field_definitions = {}
            for field_name, type_desc in output_schema.items():
                # Handle optional fields
                required = not field_name.endswith("?")
                clean_name = field_name.rstrip("?")

                # Split type and description
                parts = type_desc.split(",", 1)
                field_type = parts[0].strip()
                description = parts[1].strip() if len(parts) > 1 else None

                field_definitions[clean_name] = SchemaFieldDefinition(
                    field_type=field_type,
                    required=required,
                    description=description,
                )
            config["output_schema"] = OutputSchemaDefinition(
                format=output_format,
                field_definitions=field_definitions,
            )
        else:
            config["output_schema"] = OutputSchemaDefinition(format=output_format)
        del config["output"]

    # Get template (everything after second ---)
    template = content.split("---\n", 2)[2].strip()

    return Prompt(config=PromptConfig(**config), template=template)


def get_prompt_path(prompt_name: str, version: Optional[int] = None) -> Path:
    """Get the path to a prompt file.

    Args:
        prompt_name: Path to the prompt file (e.g. 'llm_as_a_judge/exercise_only_categorical/v001.prompt')
        version: Optional version number. If not provided, latest version is used.

    Returns:
        Path to the prompt file

    Raises:
        FileNotFoundError: If no prompt files are found
        ValueError: If version is specified but not found
    """
    # If prompt_name already includes version, use it directly
    if prompt_name.endswith(".prompt"):
        prompt_path = get_prompts_dir() / prompt_name
        if not prompt_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        return prompt_path

    # Otherwise, look for versioned files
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
    required_vars = {
        name
        for name, field in prompt.config.input_schema.field_definitions.items()
        if field.required
    }

    missing_vars = required_vars - set(kwargs.keys())
    if missing_vars:
        raise ValueError(f"Missing required variables: {missing_vars}")

    extra_vars = set(kwargs.keys()) - set(prompt.config.input_schema.field_definitions.keys())
    if extra_vars:
        logger.warning(f"Extra variables provided but not used in template: {extra_vars}")

    # Convert None values to empty strings
    kwargs = {k: "" if v is None else v for k, v in kwargs.items()}

    # Replace {{var}} with {var} for Python string formatting
    template = prompt.template.replace("{{", "{").replace("}}", "}")
    return template.format(**kwargs)
