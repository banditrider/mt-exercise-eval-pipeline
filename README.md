# Exercise Evaluation Pipeline

LLM-based evaluation framework for physics exercises generated with LLM chatbots.

## Table of Contents

1. [Quick Start (TLDR)](#tldr)
2. [Installation](#installation)
3. [Using the Pipeline](#using-the-pipeline)
   - [Run Evaluation](#1-run-evaluation)
   - [Aggregate Results](#2-aggregate-results)
   - [Run Analysis](#3-run-analysis)
   - [Generate Reports](#4-generate-reports)
4. [Project Structure](#project-structure)
5. [Configuration](#configuration)
   - [YAML Configuration](#yaml-configuration-configconfigyaml)
   - [Environment Variables](#environment-variables-env)
   - [Using Configuration in Code](#using-configuration-in-code)
6. [Extending the Code](#extending-the-code)
   - [Adding Analysis Steps](#adding-new-analysis-steps)
   - [Adding Evaluation Methods](#adding-new-evaluation-methods)
   - [Adding Reporting Steps](#adding-new-reporting-steps)
7. [Development](#development)
   - [Poetry Commands](#common-poetry-commands)
   - [Environment Management](#environment-management)
   - [IDE Configuration](#ide-configuration)
   - [Logging](#logging)
   - [Code Quality Tools](#code-quality-tools)
   - [Pre-commit Hooks](#pre-commit-hooks)
   - [Best Practices](#best-practices)
   - [Testing](#testing)

## TLDR

```bash
# Setup
git clone git@gitlab.ethz.ch:geislert/mt-exercise-eval-pipeline.git
cd mt-exercise-eval-pipeline
make setup  # Install dependencies and pre-commit hooks

# Development
poetry shell  # Activate environment
make check   # Run format, lint, and test
make format  # Format code with black and isort
make lint    # Run flake8 and mypy
make test    # Run tests
make coverage  # Generate coverage report
make clean   # Clean up temporary files

# Key Files
config/config.yaml  # Main configuration
.env  # API keys & secrets (gitignored)
src/exercise_eval/  # Source code
tests/  # Test files
output/  # Generated files (gitignored)
data/prompts/  # Prompt templates
Makefile  # Common development commands
setup.cfg  # Tool configurations

# Tools
- Python 3.13
- Poetry for dependency management
- pytest for testing
- black+isort+flake8 for code quality
- mypy for type checking
- pre-commit hooks for automated checks
- GNU Make for common tasks
```

## Installation

1. Install Python 3.13 (Ubuntu/Debian):
   ```bash
   # Update system packages
   sudo apt update && sudo apt upgrade -y

   # Install repository management tools
   sudo apt install software-properties-common -y

   # Add the Deadsnakes PPA for Python 3.13
   sudo apt-add-repository ppa:deadsnakes/ppa

   # Update package lists
   sudo apt update

   # Install Python 3.13
   sudo apt install python3.13
   ```

2. Clone the repository:
   ```bash
   git clone git@gitlab.ethz.ch:geislert/mt-exercise-eval-pipeline.git
   cd mt-exercise-eval-pipeline
   ```

3. Install Poetry (if not already installed):
   ```bash
   curl -sSL https://install.python-poetry.org | python3 -

   # Add Poetry to your PATH
   export PATH="/home/$USER/.local/bin:$PATH"

   # If you're using bash (default), add to .bashrc
   echo 'export PATH="/home/$USER/.local/bin:$PATH"' >> ~/.bashrc
   source ~/.bashrc

   # If you're using zsh, add to .zshrc instead
   # echo 'export PATH="/home/$USER/.local/bin:$PATH"' >> ~/.zshrc
   # source ~/.zshrc
   ```

4. Configure Poetry to use Python 3.13:
   ```bash
   # Tell Poetry which Python version to use for this project
   poetry env use python3.13

   # Install dependencies and pre-commit hooks
   poetry install
   poetry run pre-commit install
   poetry run pre-commit install --hook-type post-merge  # Install post-merge hooks
   ```

5. Set up your environment variables:
   ```bash
   # Create a copy of the example environment file
   cp .env.example .env

   # Open .env in your preferred editor
   nano .env  # or vim .env, code .env, etc.
   ```

   Add your API keys and other sensitive information to the `.env` file:
   ```ini
   # Required API Keys
   OPENAI_API_KEY=your-actual-openai-api-key
   ANTHROPIC_API_KEY=your-actual-anthropic-api-key

   # Optional: Organization ID for OpenAI (if you have one)
   OPENAI_ORG_ID=your-org-id

   # The rest of the settings can be left as default or customized as needed
   ```

   **Important**: Never commit your `.env` file to version control! It's already in `.gitignore` to prevent accidental commits.

6. Activate the virtual environment:
   ```bash
   poetry shell
   ```

## Using the Pipeline

The evaluation pipeline consists of several steps that can be run independently:

### 1. Run Evaluation

Run the evaluation pipeline to process exercises:

```bash
# Run with default configuration
python src/run_eval.py

# Run with specific config and limits
python src/run_eval.py --eval-config data/eval_configs/your_config.yaml --max-exercises 10 --metrics task-is-clear bias-free-language
```

Configuration is managed in `config/config.yaml` and evaluation-specific configs in `data/eval_configs/`.

## API Support

The evaluation pipeline supports live API calls for model evaluations.

### 2. Aggregate Results

After running evaluations, aggregate the results:

```bash
python -m src.utils.annotation_aggregator
```

This combines results from multiple evaluation runs and expert annotations into a single file.

### 3. Run Analysis

Analyze the aggregated results:

```bash
python -m src.analysis.analyze_annotations
```

This runs various statistical analyses including:
- Basic statistics (frequencies, distributions)
- Correlations between expert and non-expert annotations
- Classification metrics
- Advanced statistical measures

### 4. Generate Reports

*Coming Soon*: The reporting system is currently under development.

## Project Structure

The project follows a modern Python package structure:
```
exercise-eval/
├── src/                    # Source directory
│   ├── evaluation_methods/ # Evaluation method implementations
│   │   ├── __init__.py    # Base evaluation method interface
│   │   ├── registry.py    # Method registration system
│   │   └── llm_as_a_judge/# LLM-as-a-judge method package
│   │       ├── __init__.py
│   │       ├── method.py  # Main implementation
│   │       └── schemas.py # Method-specific schemas
│   └── utils/             # Utility functions
│       └── ...
├── config/                 # Configuration files
│   └── config.yaml        # Main configuration
├── data/                   # Data directory
├── output/                # Output directory
├── tests/                 # Test files
├── .env                   # Environment variables (not in git)
├── .env.example           # Example environment file
├── pyproject.toml         # Poetry configuration
└── README.md
```

## Configuration

The project uses a simple and flexible configuration system combining YAML files and environment variables.

### YAML Configuration (`config/config.yaml`)

All configuration is managed in a single YAML file. Example:
```yaml
project:
  name: "Exercise Evaluation Framework"
  version: "0.1.0"

models:
  default:
    temperature: 0.7
    max_tokens: 2000
    model: "gpt-4"

api:
  base_url: "https://api.openai.com/v1"
  timeout: 30
  key: ${OPENAI_API_KEY}  # Uses environment variable

output:
  base_dir: "output"
  file_format: "json"

logging:
  level: "INFO"
```

### Environment Variables (`.env`)

Sensitive information and environment-specific settings are stored in the `.env` file:
```ini
# Required API Keys
OPENAI_API_KEY=your-actual-openai-api-key
ANTHROPIC_API_KEY=your-actual-anthropic-api-key

# Optional: Organization ID for OpenAI (if you have one)
OPENAI_ORG_ID=your-org-id
```

### Using Configuration in Code

The configuration system uses a custom `DotDict` class that provides both dot notation and dictionary-style access to configuration values:

```python
from exercise_eval.config import config

# Dot notation (recommended)
print(config.project.name)
print(config.models.default.temperature)

# Dictionary-style access
print(config["project"]["name"])
print(config["models"]["default"]["temperature"])

# Accessing model configurations
for model_name in config.models.available_models.keys():
    model_config = config.models.available_models[model_name]
    print(f"Model: {model_name}")
    print(f"  Type: {model_config.model_type}")
    print(f"  API Version: {model_config.api_version}")

# Using get() with default values
debug_level = config.logging.console.get("level", "INFO")

# Converting to regular dictionary if needed
config_dict = config.to_dict()

# Iterating over configuration sections
for section, settings in config.items():
    print(f"Section: {section}")
    for key, value in settings.items():
        print(f"  {key}: {value}")

# Checking for existence of configuration options
if hasattr(config.models, "custom_settings"):
    custom_settings = config.models.custom_settings
else:
    custom_settings = {}

# Getting all available models
available_models = list(config.models.available_models.keys())

# Working with nested configurations
api_config = config.apis.azure_openai
print(f"API Base URL: {api_config.base_url}")
print(f"API Timeout: {api_config.timeout}")
```

The configuration system automatically:
- Loads values from `config/config.yaml`
- Substitutes environment variables (e.g., `${OPENAI_API_KEY}` becomes the actual key from `.env`)
- Provides nested access to all configuration values
- Supports dictionary-like operations (keys(), values(), items(), get())
- Allows iteration over configuration sections
- Maintains type hints and IDE autocompletion support

#### Best Practices

1. **Prefer Dot Notation**:
   ```python
   # Good: Clear and concise
   model_type = config.models.default.model_type

   # Less preferred: More verbose
   model_type = config["models"]["default"]["model_type"]
   ```

2. **Use get() for Optional Values**:
   ```python
   # Good: Provides default value if key doesn't exist
   timeout = config.api.get("timeout", 30)

   # Avoid: May raise AttributeError
   timeout = config.api.timeout
   ```

3. **Check for Existence**:
   ```python
   # Good: Safe checking for optional sections
   if hasattr(config.models, "experimental"):
       experimental_config = config.models.experimental
   ```

4. **Type Safety**:
   ```python
   # The configuration system preserves types from YAML
   temperature: float = config.models.default.temperature
   max_tokens: int = config.models.default.max_tokens
   model_name: str = config.models.default.model
   ```

5. **Working with Lists/Dictionaries**:
   ```python
   # Iterating over models
   for model_name, model_config in config.models.available_models.items():
       if model_config.model_type == "chat":
           print(f"{model_name} is a chat model")
   ```

6. **Converting to Dictionary**:
   ```python
   # When you need a regular dictionary (e.g., for serialization)
   config_dict = config.to_dict()
   import json
   json.dumps(config_dict)
   ```

### Adding New Configuration

To add new configuration options:

1. Simply add them to `config/config.yaml`:
   ```yaml
   new_feature:
     setting1: value1
     setting2: value2
   ```

2. Use them in your code:
   ```python
   from exercise_eval import config

   value = config.new_feature.setting1
   ```

### Environment Variable Substitution

Use environment variables in `config.yaml` with `${VAR_NAME}` syntax:
```yaml
api:
  key: ${OPENAI_API_KEY}  # Will be replaced with value from .env
```

### Evaluation Method Configuration

Each evaluation method can be configured through the evaluation config files in `data/eval_configs/`. The technique ID format is method-specific. For example, the LLM-as-a-judge method uses:

```yaml
metrics:
  task-is-clear:
    eval_techniques:
      - llm-as-a-judge/exercise-only-categorical/v001/gpt-4o-mini
      - llm-as-a-judge/exercise-only-categorical/v001/gpt-4o
```

The technique ID format is:
- `method_name/prompt_type/prompt_version/model`
- Example: `llm-as-a-judge/exercise-only-categorical/v001/gpt-4o-mini`

## Evaluation System

The project includes a comprehensive evaluation system for assessing programming exercises:

### Evaluation Configuration

Evaluation is configured through YAML files in `data/eval_configs/`. Each config file specifies:
- The metrics to evaluate
- The evaluation techniques to use for each metric
- Output paths and other settings

Example evaluation config (`data/eval_configs/eval_config_003_only_exercise_used.yaml`):
```yaml
version: 003
metrics_file_name: metrics_002
run_output_folder_path: output/eval_runs

metric_methods:
  task-is-clear:
    eval_techniques:
      - llm-as-a-judge/exercise-only-categorical/v001/gpt-4o-mini
  task-is-solvable:
    eval_techniques:
      - llm-as-a-judge/exercise-only-categorical/v001/gpt-4o-mini
```

Each technique ID follows the format: `method/prompt-type/version/model`, for example:
- `llm-as-a-judge`: The evaluation method
- `exercise-only-categorical`: Type of prompt to use
- `v001`: Version of the prompt
- `gpt-4o-mini`: Model to use for evaluation

### Versioned Metrics (`data/metric_versions/`)

Metrics are versioned and stored in JSON format:
```json
{
  "version": "002",
  "metrics": [
    {
      "metric_id": "task-is-clear",
      "human_metric": "Clarity",
      "definition": "Indicates whether the task is formulated clearly...",
      "rating": "1: This is the case\n0: Student does not clearly know what they have to do.",
      "category": "Clarity and Specificity",
      "control_type": "checkbox"
    }
    // ... other metrics
  ]
}
```

### Technique Configuration

The technique configuration file (`data/technique_configs/technique_config_001.yaml`) defines the evaluation techniques that can be used to evaluate exercises. Each technique has a unique identifier and configuration:

```yaml
techniques:
  llm-as-a-judge/exercise-only-categorical:
    method: llm-as-a-judge
    config:
      models:
        - gpt-4-1106-preview
      prompt_id: exercise-only-categorical
```

The configuration includes:
- `method`: The evaluation method to use (e.g., `llm-as-a-judge`)
- `config`: Configuration specific to the evaluation method
  - `models`: List of models to use for evaluation
  - `prompt_id`: ID of the prompt template to use

### Using the Evaluation System

```python
from src.run_eval import evaluate_exercise

# Evaluate an exercise
result = evaluate_exercise(
    exercise="Write a function that calculates the factorial of a number recursively.",
    solution="def factorial(n): return 1 if n <= 1 else n * factorial(n-1)",
    prompt_name="llm_as_a_judge/evaluate_exercise",
    version=1  # Optional version number
)

# The result will be either a string or a structured output (BaseModel)
if isinstance(result, BaseModel):
    print(f"Score: {result.score}/10")
    print(f"Feedback: {result.feedback}")
    if hasattr(result, "errors"):
        print(f"Errors: {result.errors}")
    if hasattr(result, "suggestions"):
        print(f"Suggestions: {result.suggestions}")
```

### Model Support

The evaluation system supports various model types:
- Chat models (e.g., GPT-4)
- Reasoning chat models (e.g., Claude)
- Embedding models
- Image models (for future use)

Each model can be configured with specific parameters:
```yaml
gpt-4o:
  deployment_name: "Ethel_4o"
  api_version: "2024-10-21"
  model_type: "chat"
  supports_streaming: true
  supports_temperature_setting: true
  supports_structured_output: true
  supports_max_tokens: true
  max_tokens_param_location: "directly_in_model_call"
```

## Development

### Common Poetry Commands

- Add a new dependency:
  ```bash
  poetry add package-name
  ```

- Update all dependencies:
  ```bash
  poetry update
  ```

- Show installed packages:
  ```bash
  poetry show
  ```

- Remove a package:
  ```bash
  poetry remove package-name
  ```

### Environment Management

- Create/update environment:
  ```bash
  poetry install
  ```

- Activate environment:
  ```bash
  poetry shell
  ```

- Deactivate environment:
  ```bash
  exit  # or Ctrl+D
  ```

### IDE Configuration

#### Cursor
Cursor automatically respects all patterns in your `.gitignore` file, ensuring that ignored files are not sent to any AI services. If you need to exclude additional files that aren't in `.gitignore`, you can create a `.cursorignore` file with the additional patterns.

### Development

#### Logging

The project uses a comprehensive logging system that writes to both console and file:

1. **Basic Usage**:
   ```python
   from exercise_eval.utils.logging import get_logger

   # Get a logger for your module (recommended)
   logger = get_logger(__name__)  # Automatically includes module context

   # Alternative: Get the root package logger
   root_logger = get_logger()  # For general application-level logging

   # Use different log levels
   logger.debug("Detailed debug information")
   logger.info("General information")
   logger.warning("Warning message")
   logger.error("Error message")
   logger.critical("Critical error")
   ```

2. **Configuration** (in `config.yaml`):
   ```yaml
   logging:
     console:
       level: "INFO"  # Options: DEBUG, INFO, WARNING, ERROR, CRITICAL
       format: "%(asctime)s - %(levelname)s - %(name)s - %(funcName)s - %(message)s"
     file:
       level: "DEBUG"  # Typically more detailed than console
       path: "app.log"  # Relative to logs directory
       format: "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(funcName)s - %(message)s"
       max_size_mb: 10
       backup_count: 5  # Number of backup files to keep
       encoding: "utf-8"
   ```

3. **Features**:
   - Automatic initialization on package import
   - Console output for immediate feedback (default: INFO level)
   - File logging for debugging and auditing (default: DEBUG level)
   - Automatic log rotation (10MB per file, 5 backup files)
   - Different formats for console (concise) and file (detailed)
   - Module-level logging with source file, line numbers, and function names
   - Automatic log directory creation
   - Proper namespace hierarchy under "exercise_eval"

4. **Log Files**:
   - Location: `logs/app.log`
   - Rotated files: `app.log.1`, `app.log.2`, etc.
   - Debug level and above logged to file
   - Detailed format including:
     - Timestamp
     - Module name
     - Log level
     - Source file and line number
     - Function name
     - Message

5. **Best Practices**:
   - Always use `get_logger(__name__)` in modules for proper context
   - Use appropriate log levels:
     - DEBUG: Detailed information for debugging
     - INFO: General operational messages
     - WARNING: Something unexpected but handled
     - ERROR: More serious problems
     - CRITICAL: Program may not function correctly
   - Configure console level based on environment (PROD: WARNING+, DEV: INFO+)
   - Keep file logging at DEBUG for troubleshooting
   - Use f-strings or %-formatting for complex messages:
     ```python
     # Good: Efficient string formatting
     logger.debug("Processing item %d: %s", item_id, item_name)
     logger.info(f"User {username} logged in from {ip_address}")

     # Bad: String concatenation
     logger.debug("Processing item " + str(item_id) + ": " + item_name)
     ```

6. **Testing**:
   - Logs are automatically cleared between tests
   - Test output is captured and displayed on failure
   - Coverage tracking includes logging code
   - Log rotation is tested with large messages

#### Code Quality Tools

The project uses several tools to maintain code quality:

1. **Black** - Code formatting:
   ```bash
   poetry run black .  # Format all Python files
   ```

2. **isort** - Import sorting:
   ```bash
   poetry run isort .  # Sort imports in all Python files
   ```

3. **flake8** - Linting:
   ```bash
   poetry run flake8 src tests  # Check for code style issues
   ```

4. **mypy** - Type checking:
   ```bash
   poetry run mypy src tests  # Check type hints
   ```

#### Pre-commit Hooks

The project uses pre-commit hooks to ensure code quality. Hooks are configured in `.pre-commit-config.yaml` and include:

- **Code Formatting**
  - `black`: Formats Python code
  - `isort`: Sorts imports
  - Both hooks automatically stage their changes

- **Code Quality**
  - `flake8`: Lints Python code
  - `mypy`: Type checking
  - `trailing-whitespace`: Removes trailing whitespace (auto-stages changes)
  - `end-of-file-fixer`: Ensures files end with newline (auto-stages changes)
  - Various file checks (YAML, JSON, TOML, large files)

- **Automation**
  - Post-merge hook that automatically:
    - Updates poetry dependencies (`poetry install`)
    - Updates pre-commit hook installations
    - Runs after every `git pull` or `git merge`

The hooks are installed during project setup. If you need to manually install or update them:
```bash
# Install/update all hooks
pre-commit install  # Standard pre-commit hooks
pre-commit install --hook-type post-merge  # Post-merge automation

# Run hooks manually
pre-commit run --all-files  # Run all hooks
pre-commit run <hook-id>  # Run specific hook
```

### Best Practices

1. **Code Style**:
   - Follow PEP 8 guidelines (enforced by flake8)
   - Use Black for consistent formatting
   - Sort imports with isort
   - Maximum line length is 100 characters

2. **Type Hints**:
   - Use type hints for all function arguments and return values
   - Run mypy to verify type correctness
   - Use `typing` module for complex types

3. **Documentation**:
   - Add docstrings to all modules, classes, and functions
   - Follow Google docstring format
   - Keep the README up to date
   - Document configuration changes

4. **Testing**:
   - Write unit tests for new functionality
   - Maintain test coverage above 80%
   - Use pytest fixtures for test setup
   - Mark integration tests with `@pytest.mark.integration`

5. **Version Control**:
   - Write clear commit messages
   - Use feature branches for development
   - Run pre-commit hooks before committing
   - Don't commit sensitive information

6. **Dependencies**:
   - Manage dependencies with Poetry
   - Pin dependency versions
   - Keep dependencies up to date
   - Use development dependencies appropriately

### Testing

The project uses pytest for testing. Tests are located in the `tests/` directory.

#### Running Tests

Run all tests (excluding integration tests):
```bash
poetry run pytest
```

Run integration tests (uses real config and API calls):
```bash
poetry run pytest -m integration
```

Run all tests including integration:
```bash
poetry run pytest --run-integration
```

Run specific test file:
```bash
poetry run pytest tests/test_config.py  # Unit tests
poetry run pytest tests/test_integration.py  # Integration tests
```

#### Coverage Reports

The tests automatically generate coverage data. To view it:

1. Terminal report (automatic with tests):
   ```bash
   poetry run pytest  # Coverage summary shown after tests
   ```

2. HTML report (interactive):
   ```bash
   poetry run pytest  # Report automatically generated in output/coverage
   # Open output/coverage/index.html in your browser
   ```

## Future Development

### Prompt Management & Performance Tracking

The framework can be enhanced with modern tools for prompt engineering and performance monitoring:

#### Prompt Management
- **Langfuse**: Version control and collaborative editing for prompts, with LangChain integration
- **LLMStudio**: Interactive prompt design with centralized model access and Postgres storage
- **Promptim**: Automated prompt optimization with LangSmith integration
- **GPT Prompt Engineer**: Automated prompt generation and testing system that:
  - Generates multiple candidate prompts based on task description
  - Tests prompts against provided test cases
  - Ranks prompts using ELO rating system
  - Supports GPT-4, Claude 3, and model conversion workflows
- **LangBear**: Open-source prompt management for LangChain with:
  - On-the-fly prompt editing and deployment
  - Localization support
  - Real-time monitoring and ratings
  - Built-in A/B testing capabilities
- **OpenPrompt**: Open-source framework for prompt-learning with:
  - Unified interface for multiple PLMs
  - Flexible template language
  - Support for various prompting methods
  - Built-in verbalizer system
  - Generation paradigm for all tasks
- **PromptTools**: Comprehensive prompt engineering toolkit offering:
  - Automated prompt testing and evaluation
  - Performance comparison across models
  - Cost and latency tracking
  - Integration with popular LLM providers

#### Performance Tracking
- **LangSmith**: Debug, test, and monitor LLM applications with full visibility into model I/O
- **Pezzo**: Open-source prompt management with performance metrics
- **Agenta**: Rapid prototyping and collaborative development with tracking features

#### Integration Goals
1. Version-controlled prompt templates
2. A/B testing of different prompts
3. Performance metrics dashboard
4. Automated prompt optimization
5. Cost and latency tracking
6. Automated prompt generation and testing pipeline
7. Model conversion workflows for cost optimization

These improvements will enhance prompt engineering workflow and enable data-driven optimization of the evaluation process.

## Prompt Management

The project includes a robust prompt management system that supports versioned prompts with input/output schema validation.

### Prompt Structure

Prompts are stored in `data/prompts/` with a structured format:
```
data/prompts/
└── llm_as_a_judge/
    └── examples/
        ├── v001.prompt  # Text output format
        ├── v002.prompt  # JSON output format
        ├── v003.prompt  # Flat schema example
        └── v004.prompt  # Nested schema example
```

Each prompt file uses YAML frontmatter for configuration:
```yaml
---
model: gpt-4o-mini
input_schema:
  exercise: string, the exercise description
  solution: string, the submitted solution code
output_schema:
  format: json
  field_definitions:
    score: number, overall score out of 10
    feedback: string, brief feedback
parameters:
  max_tokens: 2000
  temperature: 0.7
---
Template content here with {{variables}}
```

### Using Prompts in Code

```python
from src.utils.prompts import load_prompt
from src.utils.run_models import run_prompt

# Load a specific version of a prompt
prompt = load_prompt("llm_as_a_judge/examples", version=2)

# Run the prompt with inputs
response = await run_prompt(
    prompt_name="llm_as_a_judge/examples",
    prompt_inputs={
        "exercise": "Write a factorial function",
        "solution": "def factorial(n): return 1 if n <= 1 else n * factorial(n-1)"
    },
    version=2  # Optional, uses latest version if not specified
)

# The response will be validated against the output schema
```

### Schema Validation

The prompt system supports both flat and nested schemas:

#### Flat Schema (Input)
```yaml
input_schema:
  exercise: string
  solution: string
  test_cases?: string[]  # Optional field (note the ?)
  time_limit?: number
```

#### Nested Schema (Output)
```yaml
output_schema:
  format: json
  field_definitions:
    score: number
    feedback: string
    evaluation.correctness.score: number
    evaluation.style.issues?: string[]
    metadata.timestamp: number
```

### Features

- **Version Control**: Prompts are versioned (v001, v002, etc.)
- **Schema Validation**: Input and output validation using Pydantic
- **Format Support**: Both text and JSON output formats
- **Optional Fields**: Support for optional fields with `?` suffix
- **Nested Structures**: Support for nested JSON schemas
- **Parameter Control**: Configure model parameters per prompt
- **Template Variables**: Use `{{variable}}` syntax in templates
- **Automatic Latest**: Automatically use latest version if not specified

### Best Practices

1. **Use run_prompt**:
   - Handles both structured and unstructured output
   - Manages model configuration automatically
   - Returns both parsed result and raw response

2. **Define Clear Schemas**:
   - Use Pydantic models for validation
   - Include field descriptions
   - Keep output schema field descriptions very short to avoid prompt flagging
   - Mark optional fields with `?`
   - Set appropriate defaults

3. **Version Prompts**:
   - Keep prompt versions in separate files
   - Document changes between versions
   - Use version control for prompts

4. **Error Handling**:
```python
try:
    result, raw_response, formatted_prompt = await run_prompt(...)
    if isinstance(result, BaseModel):
        # Handle structured output
        score = result.score
    else:
        # Handle parsed JSON
        score = result.get("score", 0)
except Exception as e:
    logger.error(f"Prompt execution failed: {e}")
```

5. **Output Schema Best Practices**:
   ```yaml
   # Good - Short field descriptions
   output_schema:
     format: json
     field_definitions:
       score: number, 0-10 score
       feedback: string, brief feedback
       errors: string[], error list

   # Bad - Too verbose descriptions that might trigger flagging
   output_schema:
     format: json
     field_definitions:
       score: number, a comprehensive evaluation score ranging from 0 to 10 based on multiple criteria
       feedback: string, detailed explanatory feedback about the submission's strengths and weaknesses
       errors: string[], extensive list of all identified errors with detailed explanations
   ```

## Structured Output with LLMs

The framework provides two ways to handle structured output from LLMs:

1. **Using run_prompt (Recommended)**:
```python
from src.utils.run_prompts import run_prompt
from pydantic import BaseModel, Field

class ExerciseEvalOutput(BaseModel):
    score: float = Field(description="Score from 0-10")
    feedback: str = Field(description="Detailed feedback")
    errors: List[str] = Field(description="List of errors", default_factory=list)
    suggestions: List[str] = Field(description="Improvement suggestions", default_factory=list)

# Run prompt and get structured output
result, raw_response, formatted_prompt = await run_prompt(
    prompt_name="llm_as_a_judge/examples",  # Prompt template to use
    prompt_inputs={                         # Variables for the prompt template
        "exercise": exercise_text,
        "solution": solution_text,
    },
    model_override="gpt-4",                # Optional: override model from prompt config
    temperature_override=0.3,              # Optional: override temperature
    reasoning_effort_override="high",      # Optional: set reasoning effort for supported models
)

# result is either a BaseModel (if structured output worked) or parsed JSON
if isinstance(result, BaseModel):
    print(f"Score: {result.score}/10")
    print(f"Feedback: {result.feedback}")
```

2. **Direct Model Access (For Testing/Development)**:
```python
from src.utils.models import get_azure_model, get_model_config

# Get model configuration
model_config = get_model_config("gpt-4")

# Initialize model with parameters
model = get_azure_model(
    model_name="gpt-4",
    disable_streaming=True,
    max_tokens=1000,
    temperature=0.3,
    reasoning_effort="high"  # Only for models that support it
)

# For models supporting structured output
if model_config.supports_structured_output:
    model_with_schema = model.with_structured_output(ExerciseEvalOutput)
    result = await model_with_schema.ainvoke(formatted_prompt)
else:
    # Manual JSON parsing
    response = await model.ainvoke(formatted_prompt)
    result = validate_json_response_with_schema(response.content, ExerciseEvalOutput)
```

### Prompt System

The framework uses a YAML-based prompt template system:

1. **Prompt Structure**:
```yaml
# data/prompts/llm_as_a_judge/examples/v2.prompt
model: gpt-4  # Default model to use
input_schema:  # Required input variables
  exercise: string, The exercise text
  solution: string, The proposed solution
output_schema:  # Expected output format
  format: json
  schema:
    score: number, Score from 0-10
    feedback: string, Detailed feedback
    errors?: string[], List of identified errors  # Optional field
    suggestions?: string[], Suggested improvements  # Optional field
parameters:  # Optional model parameters
  max_tokens: 1000
  temperature: 0.3
  reasoning_effort: high  # For models that support it
---
You are an expert evaluator. Rate this exercise and solution:

Exercise:
{{exercise}}

Solution:
{{solution}}

Provide your evaluation in JSON format with:
- score (0-10)
- detailed feedback
- list of errors (if any)
- improvement suggestions (if any)
```

2. **Loading and Using Prompts**:
```python
from src.schemas.prompt_schema import load_prompt, format_prompt

# Load prompt template
prompt = load_prompt("llm_as_a_judge/examples", version=2)

# Format prompt with variables
formatted = format_prompt(prompt,
    exercise="Calculate velocity...",
    solution="v = d/t..."
)

# Get output schema if needed
output_schema = prompt.get_output_schema()
```

3. **Prompt Configuration**:
- Prompts are versioned with `v1.prompt`, `v2.prompt` etc.
- Input/output schemas are validated automatically
- Environment variables can be used in configuration
- Models and parameters can be overridden when running

### Best Practices

1. **Use run_prompt**:
   - Handles both structured and unstructured output
   - Manages model configuration automatically
   - Returns both parsed result and raw response

2. **Define Clear Schemas**:
   - Use Pydantic models for validation
   - Include field descriptions
   - Keep output schema field descriptions very short to avoid prompt flagging
   - Mark optional fields with `?`
   - Set appropriate defaults

3. **Version Prompts**:
   - Keep prompt versions in separate files
   - Document changes between versions
   - Use version control for prompts

4. **Error Handling**:
```python
try:
    result, raw_response, formatted_prompt = await run_prompt(...)
    if isinstance(result, BaseModel):
        # Handle structured output
        score = result.score
    else:
        # Handle parsed JSON
        score = result.get("score", 0)
except Exception as e:
    logger.error(f"Prompt execution failed: {e}")
```

5. **Output Schema Best Practices**:
   ```yaml
   # Good - Short field descriptions
   output_schema:
     format: json
     field_definitions:
       score: number, 0-10 score
       feedback: string, brief feedback
       errors: string[], error list

   # Bad - Too verbose descriptions that might trigger flagging
   output_schema:
     format: json
     field_definitions:
       score: number, a comprehensive evaluation score ranging from 0 to 10 based on multiple criteria
       feedback: string, detailed explanatory feedback about the submission's strengths and weaknesses
       errors: string[], extensive list of all identified errors with detailed explanations
   ```

## Extending the Code

### Adding New Analysis Steps

1. Create a new class in `src/analysis/` inheriting from `AnalysisStep`:
```python
from src.analysis.base import AnalysisStep
from typing import TypeVar, Dict

T = TypeVar('T')  # Your result type

class YourAnalysis(AnalysisStep[T]):
    def analyze(self, annotations: Annotations) -> T:
        # Your analysis logic here
        pass
```

2. Register your step in `src/analysis/analyze_annotations.py`:
```python
runner.register_step("your_analysis", YourAnalysis())
```

### Adding New Evaluation Methods

To add a new evaluation method:

1. Create a new directory under `src/evaluation_methods/` for your method
2. Implement the required components:
   - `schemas.py`: Define method-specific schemas (e.g., technique IDs, configurations)
   - `method.py`: Implement the evaluation logic by subclassing `EvaluationMethod`
   - `__init__.py`: Export the necessary classes
3. Register your method in `src/evaluation_methods/registry.py`

Example structure for a new method:
```python
# method.py
class MyEvaluationMethod(EvaluationMethod):
    def validate_technique_id(self, technique_id: str) -> None:
        # Implement validation logic
        pass

    def get_config_from_technique_id(self, technique_id: str) -> Dict[str, Any]:
        # Implement config generation
        pass

    async def evaluate(self, technique_meta: MethodMetadata) -> List[Tuple[Union[float, bool], Dict[str, Any]]]:
        # Implement evaluation logic
        pass
```

### Adding New Reporting Steps

The reporting system is under development. Documentation will be added once the implementation is complete.

## Development Tools

### Pre-commit Hooks

The project uses pre-commit hooks to ensure code quality. Hooks are configured in `.pre-commit-config.yaml` and include:

- **Code Formatting**
  - `black`: Formats Python code
  - `isort`: Sorts imports
  - Both hooks automatically stage their changes

- **Code Quality**
  - `flake8`: Lints Python code
  - `mypy`: Type checking
  - `trailing-whitespace`: Removes trailing whitespace (auto-stages changes)
  - `end-of-file-fixer`: Ensures files end with newline (auto-stages changes)
  - Various file checks (YAML, JSON, TOML, large files)

- **Automation**
  - Post-merge hook that automatically:
    - Updates poetry dependencies (`poetry install`)
    - Updates pre-commit hook installations
    - Runs after every `git pull` or `git merge`

The hooks are installed during project setup. If you need to manually install or update them:
```bash
# Install/update all hooks
pre-commit install  # Standard pre-commit hooks
pre-commit install --hook-type post-merge  # Post-merge automation

# Run hooks manually
pre-commit run --all-files  # Run all hooks
pre-commit run <hook-id>  # Run specific hook
```

### Best Practices

1. **Code Style**:
   - Follow PEP 8 guidelines (enforced by flake8)
   - Use Black for consistent formatting
   - Sort imports with isort
   - Maximum line length is 100 characters

2. **Type Hints**:
   - Use type hints for all function arguments and return values
   - Run mypy to verify type correctness
   - Use `typing` module for complex types

3. **Documentation**:
   - Add docstrings to all modules, classes, and functions
   - Follow Google docstring format
   - Keep the README up to date
   - Document configuration changes

4. **Testing**:
   - Write unit tests for new functionality
   - Maintain test coverage above 80%
   - Use pytest fixtures for test setup
   - Mark integration tests with `@pytest.mark.integration`

5. **Version Control**:
   - Write clear commit messages
   - Use feature branches for development
   - Run pre-commit hooks before committing
   - Don't commit sensitive information

6. **Dependencies**:
   - Manage dependencies with Poetry
   - Pin dependency versions
   - Keep dependencies up to date
   - Use development dependencies appropriately
