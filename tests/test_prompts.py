"""Tests for the prompt loading and management functionality."""

import json
from pathlib import Path
from typing import Generator

import pytest
import yaml
from pydantic import ValidationError

from src.utils.prompts import (
    InputSchema,
    OutputSchema,
    Prompt,
    PromptConfig,
    PromptParameters,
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
input:
  schema:
    text: string
output:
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
input:
  schema:
    text: string
output:
  format: json
  schema:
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
    schema = OutputSchema(format="text")
    assert schema.format == "text"
    assert schema.schema is None

    # Valid JSON output with schema
    schema = OutputSchema(
        format="json",
        schema={"summary": "string, brief summary", "keywords?": "string[], key topics"},
    )
    assert schema.format == "json"
    assert "summary" in schema.schema
    assert "keywords?" in schema.schema

    # Invalid schema format
    with pytest.raises(ValidationError):
        OutputSchema(format="json", schema={"field": "invalid type format"})

    # Test invalid type
    with pytest.raises(ValidationError):
        OutputSchema(format="json", schema={"field": "unknown_type, description"})

    # Test missing comma in description
    with pytest.raises(ValidationError):
        OutputSchema(format="json", schema={"field": "string description without comma"})

    # Test array type validation
    schema = OutputSchema(
        format="json",
        schema={"tags": "string[], list of tags", "counts?": "number[], optional counts"},
    )
    parsed = schema.parse_json_schema()
    assert parsed["tags"]["type"] == "string[]"
    assert parsed["tags"]["required"] is True
    assert parsed["counts"]["type"] == "number[]"
    assert parsed["counts"]["required"] is False


def test_prompt_loading(mock_project_root: None, test_prompts_dir: Path) -> None:
    """Test loading prompts from files."""
    # Load specific version
    prompt = load_prompt("test", version=1)
    assert prompt.config.model == "gpt-4o"
    assert prompt.config.parameters.max_tokens == 2000
    assert prompt.config.parameters.temperature == 0.7
    assert prompt.config.output.format == "text"

    # Load latest version (should be v002)
    prompt = load_prompt("test")
    assert prompt.config.output.format == "json"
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
    schema = prompt.config.output.parse_json_schema()

    # Check required field
    assert schema["summary"]["required"] is True
    assert schema["summary"]["type"] == "string"

    # Check optional fields
    assert schema["sentiment"]["required"] is False
    assert schema["keywords"]["type"] == "string[]"

    # Check descriptions
    assert "brief summary" in schema["summary"]["description"]
    assert "detected sentiment" in schema["sentiment"]["description"]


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


def test_parse_prompt_file() -> None:
    """Test parsing of prompt files."""
    # Valid prompt with all fields
    content = """---
model: gpt-4o
input:
  schema:
    text: string
output:
  format: json
  schema:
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
