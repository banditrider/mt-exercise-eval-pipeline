"""Tests for the prompt loading and management functionality."""

import json
from pathlib import Path
from typing import Generator

import pytest
import yaml
from pydantic import BaseModel, ValidationError

from src.schemas.prompt_schema import (
    InputSchemaDefinition,
    OutputSchemaDefinition,
    Prompt,
    PromptConfig,
    PromptParameters,
    SchemaFieldDefinition,
    create_schema_model,
    format_prompt,
    load_prompt,
    parse_prompt_file,
)


@pytest.fixture
def test_prompts_dir(tmp_path: Path) -> Path:
    """Create a temporary prompts directory with test prompts."""
    # Create the full directory structure
    prompts_dir = tmp_path / "data" / "prompts" / "test"
    prompts_dir.mkdir(parents=True)

    # Create v001.prompt - text output
    v001_content = """---
model: gpt-4o
input_schema:
  text: string
output_schema:
  format: text
parameters:
  max_tokens: 2000
  temperature: 0.7
---
Process the following text:

Text: {{text}}

Provide a concise summary."""

    v001_path = prompts_dir / "v001.prompt"
    v001_path.write_text(v001_content)

    # Create v002.prompt - JSON output
    v002_content = """---
model: gpt-4o
input_schema:
  text: string
output_schema:
  format: json
  field_definitions:
    summary: string, brief summary of the text
    sentiment?: string, detected sentiment if any
    keywords?: string[], key topics or themes
parameters:
  max_tokens: 1000
  temperature: 0.5
---
Analyze the following text and provide structured output:

Text: {{text}}

Provide analysis in the requested JSON format."""

    v002_path = prompts_dir / "v002.prompt"
    v002_path.write_text(v002_content)

    return tmp_path


@pytest.fixture
def mock_project_root(monkeypatch: pytest.MonkeyPatch, test_prompts_dir: Path) -> None:
    """Mock the project root to use our test directory."""
    # Mock both get_project_root and get_prompts_dir
    monkeypatch.setattr("src.utils.paths.get_project_root", lambda: test_prompts_dir)
    monkeypatch.setattr(
        "src.utils.paths.get_prompts_dir", lambda: test_prompts_dir / "data" / "prompts"
    )


def test_prompt_parameters_validation() -> None:
    """Test validation of prompt parameters."""
    # Valid parameters
    params = PromptParameters(max_tokens=1000, temperature=0.7)
    assert params.max_tokens == 1000
    assert params.temperature == 0.7

    # Optional parameters
    params = PromptParameters()
    assert params.max_tokens is None
    assert params.temperature is None

    # Invalid temperature
    with pytest.raises(ValidationError):
        PromptParameters(temperature="invalid")


def test_output_schema_validation() -> None:
    """Test validation of output schema."""
    # Valid text output
    schema = OutputSchemaDefinition(format="text")
    assert schema.format == "text"
    assert schema.field_definitions is None

    # Valid JSON output with schema
    schema = OutputSchemaDefinition(
        format="json",
        field_definitions={
            "summary": SchemaFieldDefinition(
                field_type="string", required=True, description="brief summary"
            ),
            "keywords": SchemaFieldDefinition(
                field_type="string[]", required=False, description="key topics"
            ),
        },
    )
    assert schema.format == "json"
    assert "summary" in schema.field_definitions
    assert "keywords" in schema.field_definitions

    # Test array type validation
    schema = OutputSchemaDefinition(
        format="json",
        field_definitions={
            "tags": SchemaFieldDefinition(
                field_type="string[]", required=True, description="list of tags"
            ),
            "counts": SchemaFieldDefinition(
                field_type="number[]", required=False, description="optional counts"
            ),
        },
    )
    output_model = create_schema_model(schema.field_definitions, "TestModel")
    assert issubclass(output_model, BaseModel)

    # Create and validate an instance
    instance = output_model(tags=["a", "b"], counts=[1, 2])
    assert instance.tags == ["a", "b"]
    assert instance.counts == [1, 2]

    # Test validation errors
    with pytest.raises(ValidationError):
        output_model(tags=123)  # Should be a list
    with pytest.raises(ValidationError):
        output_model(tags=["a"], counts=["not a number"])


def test_prompt_loading(mock_project_root: None, test_prompts_dir: Path) -> None:
    """Test loading prompts from files."""
    # Load specific version
    prompt = load_prompt("test", version=1)
    assert prompt.config.model == "gpt-4o"
    assert prompt.config.parameters.max_tokens == 2000
    assert prompt.config.parameters.temperature == 0.7
    assert prompt.config.output_schema.format == "text"

    # Load latest version (should be v002)
    prompt = load_prompt("test")
    assert prompt.config.output_schema.format == "json"
    assert prompt.config.parameters.max_tokens == 1000
    assert prompt.config.parameters.temperature == 0.5

    # Test non-existent prompt
    with pytest.raises(FileNotFoundError):
        load_prompt("nonexistent")

    # Test non-existent version
    with pytest.raises(ValueError):
        load_prompt("test", version=999)


def test_json_schema_parsing(mock_project_root: None, test_prompts_dir: Path) -> None:
    """Test parsing of JSON schema."""
    prompt = load_prompt("test", version=2)
    output_model = prompt.create_output_model()
    assert output_model is not None

    # Create a valid instance
    instance = output_model.model_construct(
        summary="Test summary", sentiment="positive", keywords=["test", "example"]
    )
    assert instance.summary == "Test summary"
    assert instance.sentiment == "positive"
    assert instance.keywords == ["test", "example"]

    # Test required fields
    with pytest.raises(ValidationError):
        output_model.model_construct(sentiment="positive")  # Missing required summary

    # Test optional fields
    instance = output_model.model_construct(summary="Test summary")  # Optional fields omitted
    assert instance.summary == "Test summary"
    # Optional fields should be present but None
    assert instance.sentiment is None
    assert instance.keywords is None


def test_prompt_formatting(mock_project_root: None, test_prompts_dir: Path) -> None:
    """Test formatting prompts with variables."""
    prompt = load_prompt("test", version=1)

    # Valid formatting
    formatted = format_prompt(prompt, text="Hello world")
    assert "Text: Hello world" in formatted

    # Missing required variable
    with pytest.raises(ValueError, match="Missing required variables"):
        format_prompt(prompt)

    # Extra variables
    formatted = format_prompt(prompt, text="Hello", extra="unused")
    assert "Text: Hello" in formatted

    # Test None value handling by creating a prompt with optional fields
    content = """---
model: gpt-4
input_schema:
    text: string
    sentiment?: string
    keywords?: string[]
output_schema:
    format: text
---
Text: {{text}}
Sentiment: {{sentiment}}
Keywords: {{keywords}}"""

    prompt_with_optional = parse_prompt_file(content)
    formatted = format_prompt(
        prompt_with_optional, text="Hello world", sentiment=None, keywords=None
    )
    assert "Text: Hello world" in formatted
    assert "Sentiment: " in formatted  # Empty string instead of "None"
    assert "Keywords: " in formatted  # Empty string instead of "None"


def test_parse_prompt_file() -> None:
    """Test parsing of prompt files."""
    # Valid prompt with all fields
    content = """---
model: gpt-4o
input_schema:
  text: string
output_schema:
  format: json
  field_definitions:
    summary: string, brief summary
parameters:
  max_tokens: 1000
  temperature: 0.7
---
Template content with {{text}} variable."""

    prompt = parse_prompt_file(content)
    assert prompt.config.model == "gpt-4o"
    assert prompt.config.parameters.max_tokens == 1000
    assert prompt.config.parameters.temperature == 0.7
    assert prompt.template == "Template content with {{text}} variable."

    # Invalid frontmatter format
    with pytest.raises(ValueError, match="Expected frontmatter between '---' markers"):
        parse_prompt_file("No frontmatter here")

    # Invalid YAML in frontmatter
    with pytest.raises(yaml.YAMLError):
        parse_prompt_file(
            """---
invalid: yaml: [
---
content"""
        )

    # Missing required fields
    with pytest.raises(ValidationError):
        parse_prompt_file(
            """---
model: gpt-4o
# Missing input schema
---
content"""
        )


def test_input_schema_flat_structure() -> None:
    """Test that input schema enforces flat structure."""
    # Load and verify v003 prompt with flat input schema
    prompt = load_prompt("llm_as_a_judge/examples", version=3)
    schema = prompt.config.input_schema

    # Verify all expected fields are present
    assert "exercise" in schema.field_definitions
    assert "solution" in schema.field_definitions
    assert "test_cases" in schema.field_definitions
    assert "time_limit" in schema.field_definitions
    assert "memory_limit" in schema.field_definitions
    assert "language" in schema.field_definitions
    assert "difficulty" in schema.field_definitions

    # Verify field types and optionality
    assert schema.field_definitions["exercise"].field_type == "string"
    assert schema.field_definitions["exercise"].required is True

    assert schema.field_definitions["test_cases"].field_type == "string[]"
    assert schema.field_definitions["test_cases"].required is False

    assert schema.field_definitions["time_limit"].field_type == "number"
    assert schema.field_definitions["time_limit"].required is False

    # Test nested structure rejection
    with pytest.raises(ValueError, match="Input schema must be flat"):
        InputSchemaDefinition.from_yaml_schema({"test.name": "string, nested test name"})

    with pytest.raises(ValueError, match="Input schema must be flat"):
        InputSchemaDefinition.from_yaml_schema({"metadata": "object, nested metadata"})


def test_output_schema_nested_structure() -> None:
    """Test that output schema allows nested structures for JSON format."""
    # Load and verify v004 prompt with nested output schema
    prompt = load_prompt("llm_as_a_judge/examples", version=4)
    schema = prompt.config.output_schema

    # Verify schema parsed correctly
    assert schema.format == "json"
    field_defs = schema.field_definitions
    assert len(field_defs) == 13  # Total number of fields in v004

    # Check top-level fields
    assert field_defs["score"].field_type == "number"
    assert field_defs["feedback"].field_type == "string"

    # Check nested evaluation fields
    assert field_defs["evaluation.correctness.score"].field_type == "number"
    assert not field_defs["evaluation.correctness.issues"].required
    assert field_defs["evaluation.style.score"].field_type == "number"
    assert field_defs["evaluation.efficiency.complexity.time"].field_type == "string"

    # Check deeply nested metadata fields
    assert field_defs["metadata.timestamp"].field_type == "number"
    assert field_defs["metadata.evaluator.version"].field_type == "string"
    assert field_defs["metadata.evaluator.model"].field_type == "string"

    # Create and validate output model
    output_model = prompt.create_output_model()
    assert output_model is not None

    # Test instance creation with nested data
    instance = output_model(
        score=8.5,
        feedback="Good implementation with some room for improvement",
        evaluation={
            "correctness": {
                "score": 9.0,
                "issues": ["Edge case for n=0 could be handled more explicitly"],
            },
            "style": {"score": 8.0, "issues": ["Consider adding more comments"]},
            "efficiency": {
                "score": 8.5,
                "complexity": {"time": "O(n)", "space": "O(n)"},
                "suggestions": ["Could use tail recursion optimization"],
            },
        },
        metadata={"timestamp": 1234567890, "evaluator": {"version": "1.0.0", "model": "gpt-4"}},
    )

    # Verify nested access
    assert instance.score == 8.5
    assert instance.evaluation.correctness.score == 9.0
    assert instance.evaluation.style.issues == ["Consider adding more comments"]
    assert instance.evaluation.efficiency.complexity.time == "O(n)"
    assert instance.metadata.evaluator.version == "1.0.0"

    # Test validation of nested structure
    with pytest.raises(ValidationError):
        output_model(
            score=8.5,
            feedback="Good implementation",
            evaluation={
                "correctness": {"score": "invalid", "issues": ["Issue"]},  # Should be number
                "style": {"score": 8.0},
                "efficiency": {"complexity": {"time": 123, "space": "O(1)"}},  # Should be string
            },
            metadata={
                "timestamp": "invalid",  # Should be number
                "evaluator": {"version": 1.0},  # Should be string
            },
        )
