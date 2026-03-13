# Exercise Evaluation Pipeline

LLM-based evaluation framework for physics exercises generated with LLM chatbots.

## Overview

### 1 - Source Data

- [dataset.json](data/dataset.json): All exercises generated in user study, with conversation context
- [human_annotation_final_sanity.json](data/human/human_annotation_final_sanity.json): Expert annotations for all exercises
- [study_exit_survey_simplified.csv](data/human/study_exit_survey_simplified.csv): Student responses to the user study exit survey


### 2 - LLM Evaluations

We ran LLM-as-a-judge evaluations with different models for the metrics ([metrics_002.json](data/metric_versions/metrics_002.json)) on [dataset.json](data/dataset.json) with different LLMs to obtain the evaluation data. The results are aggregated in [aggregated_annotations_final.json.gz](data/2025-06-02_21-58-50_aggregated_annotations.json.gz) together with the expert annotations.

For use, unzip [aggregated_annotations_final.json.gz](data/2025-06-02_21-58-50_aggregated_annotations.json.gz):

```bash
gzip -dk data/2025-06-02_21-58-50_aggregated_annotations.json.gz
```

See [Using the Pipeline](#using-the-pipeline) for instructions on how to run the LLM-as-a-judge evals.

### 3 - Analysis

We ran `poetry run analyze` on [aggregated_annotations_final.json.gz](data/2025-06-02_21-58-50_aggregated_annotations.json.gz) to obtain general statistics as well as correlation and classification scores in `output/analysis`.
The final analysis results used in the thesis report are additionally saved in [analysis_final_filtered.json](data/2025-06-02_21-58-50_analysis.json).


### 4 - Replicating our results

1. Install this project. See [Quick Start (TLDR)](#tldr) and [Installation](#installation).
2. To obtain our tables and final results, run the [single evaluation scripts](#single-evaluation-scripts).

All results can then be found in [output/single_evals](output/single_evals).

You may rerun the aggregation and analysis steps by running `poetry run aggregate` and `poetry run analyze`. After running the aggregation, you need to update the aggregation file used for analysis in `config.yaml`. For use with the single evaluation scripts afterwards, the new aggregation and analysis files need to be moved to the `/data` folders.

### 5. Generate Results

See [Single Evaluation Scripts](#single-evaluation-scripts).

### 6. Data Validation and Verification

The framework includes several verification scripts to ensure data quality and consistency:

1. **Normalization Failure Analysis** (`analyze-normalization-failures`):
   - Identifies values that failed to normalize properly during evaluation
   - Tracks both boolean and enum metric failures
   - Provides detailed breakdown by technique and metric
   - Shows original values and their types that caused failures
   - Generates summary tables with failure counts and types

2. **Annotation Verification** (`verify-annotations`):
   - Validates aggregated annotations against specific criteria
   - Checks for data consistency and completeness
   - Verifies metric value ranges and types
   - Ensures proper handling of special values (invalid, not_set)
   - Reports any anomalies or inconsistencies found

These verification tools help maintain data quality and identify potential issues in the evaluation process. They can be run at any time to check the current state of the data:

```bash
# Check for normalization failures
poetry run analyze-normalization-failures

# Verify annotations
poetry run verify-annotations path/to/annotations.json
```

## Table of Contents

1. [Quick Start (TLDR)](#tldr)
2. [Installation](#installation)
3. [Using the Pipeline](#using-the-pipeline)
   - [Run Evaluation](#1-run-evaluation)
   - [Continue Evaluation](#2-continue-evaluation)
   - [Aggregate Results](#3-aggregate-results)
   - [Run Analysis](#4-run-analysis)
   - [Generate Reports](#5-generate-reports)
4. [Single Evaluation Scripts](#single-evaluation-scripts)
   - [Data Analysis Scripts](#data-analysis-scripts)
   - [Statistical Analysis Scripts](#statistical-analysis-scripts)
   - [Visualization Scripts](#visualization-scripts)
5. [Project Structure](#project-structure)
6. [Configuration](#configuration)
   - [Configuration Files](#configuration-files)
   - [Evaluation Configuration](#evaluation-configuration)
   - [Using Configuration in Code](#using-configuration-in-code)
7. [Extending the Code](#extending-the-code)
   - [Adding Analysis Steps](#adding-new-analysis-steps)
   - [Adding Evaluation Methods](#adding-new-evaluation-methods)
   - [Adding Reporting Steps](#adding-new-reporting-steps)
8. [Development](#development)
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
- Python 3.11+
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
poetry run evaluate

# Run with specific config and limits
poetry run evaluate --eval-config data/eval_configs/your_config.yaml --max-exercises 10 --metrics task-is-clear bias-free-language
```

Configuration is managed in `config/config.yaml` and evaluation-specific configs in `data/eval_configs/`.

### 2. Continue Evaluation

The framework supports continuing evaluation from a previous run, which is useful for:
- Resuming after interruptions
- Re-running failed tasks
- Adding new metrics to existing evaluations

```bash
# Continue evaluation from a previous run
poetry run continue-eval results_folder_name

# Example: Continue from run at 2024-03-15_14-30-00
poetry run continue-eval 2024-03-15_14-30-00
```

The continue-eval command will:
1. Load the configuration from the previous run
2. Compare with current configuration
3. Calculate which tasks need to be rerun
4. Create a new results folder with timestamp and "rerun" suffix
5. Process only the necessary tasks
6. Track successful, failed, and skipped tasks separately

Features:
- Preserves successful results from previous run
- Creates a new results folder for the continuation
- Validates configuration compatibility
- Shows detailed progress with success rates
- Maintains complete error tracking

### 3. Aggregate Results

After running evaluations, aggregate the results:

```bash
poetry run aggregate
```

This combines results from multiple evaluation runs and expert annotations into a single file.

### 4. Run Analysis

Analyze the aggregated results:

```bash
poetry run analyze
```

This runs various statistical analyses including:
- Basic statistics (frequencies, distributions)
- Correlations between expert and non-expert annotations
- Classification metrics
- Advanced statistical measures

### 5. Generate Results

See [Single Evaluation Scripts](#single-evaluation-scripts).

## Single Evaluation Scripts

This repository contains standalone scripts in the `src/single_eval_scripts/` directory that were used to generate tables and graphs for thesis analysis. These scripts operate independently of the main pipeline and focus on specific analytical tasks.

> **Quick Start**: You can run all single evaluation scripts in the correct order using:
> ```bash
> poetry run generate-results
> ```
>
> Or run individual scripts using:
> ```bash
> poetry run results <script_name>
> # Examples:
> poetry run results make_graphs
> poetry run results descriptive
> poetry run results random_forest_analysis
> ```
>
> If you run `poetry run results` without arguments, it will show usage instructions and list all available scripts.
>
> **Required Data Files**: These scripts require the following data files to be present:
> - `data/dataset.json`: All exercises generated in user study
> - `data/human/human_annotation_final_sanity.json`: Expert annotations
> - `data/human/study_exit_survey_simplified.csv`: Student survey responses
> - `2025-06-02_21-58-50_analysis.json`: Analysis results used for metric tables

### Execution Order

The scripts are designed to be run in a specific order due to dependencies between them:

1. First (no dependencies):
   - `extract.py`: Processes and extracts data from the dataset
   - `descriptive.py`: Generates descriptive statistics
   - `random_forest_analysis.py`: Performs random forest analysis
   - `make_conti.py`: Creates contingency tables
   - `count_unrealistic.py`: Analyzes unrealistic scenarios
   - `relevant.py`: Analyzes exercise relevance metrics

2. After `extract.py`:
   - `augment_metrics.py`: Augments exercise data with metrics
   - `ave_metrics.py`: Calculates average metrics by student

3. After `descriptive.py`:
   - `make_graphs.py`: Generates visualization graphs
   - `correlation_graph.py`: Creates correlation visualizations

4. After `ave_metrics.py`:
   - `correl_calc_combined.py`: Calculates correlations with different significance levels
   - `feature_correls.py`: Analyzes feature correlations

### Table Generation

The framework includes several scripts for generating LaTeX tables:

1. **Basic Metric Tables**:
   ```bash
   # Generate tables with weighted averages (precision, recall, F1)
   poetry run results make_table

   # Generate tables with macro-averaged metrics
   poetry run results make_table_macro
   ```

2. **Metric-Specific Tables**:
   ```bash
   # Generate tables organized by metric type
   poetry run results make_tables_by_metric
   ```

Each script generates three versions of the table in the `output/single_evals/` directory:
- Full table with all metrics
- Simplified table without precision/recall
- Simplified table with shortened model names

### Data Analysis Scripts

- `descriptive.py`: Generates descriptive statistics for both numerical and radio-button type exercises
- `extract.py`: Processes and extracts data from the dataset
- `augment_metrics.py`: Augments exercise data with human annotation metrics
- `ave_metrics.py`: Calculates average metrics by student
- `count_unrealistic.py`: Analyzes and counts unrealistic exercise scenarios
- `relevant.py`: Analyzes exercise relevance metrics and calculates statistics

### Statistical Analysis Scripts

- `random_forest_analysis.py`: Performs random forest analysis to identify important features in exercise evaluation
- `correl_calc_combined.py`: Calculates correlations between objective metrics and survey results with different significance levels
- `feature_correls.py`: Analyzes correlations between different exercise features

### Visualization Scripts

- `make_graphs.py`: Generates various visualization graphs for the analysis
- `correlation_graph.py`: Creates correlation visualizations
- `make_conti.py`: Creates contingency tables and visualizations
- `performance_gap_plot.py`: Generates gap plots between weighted and macro F1-scores for all, binary, and categorical metrics. Outputs PNGs to `output/single_evals/`.

These scripts expect specific input files and generate output files used in the thesis analysis. They are designed for one-time analysis rather than continuous evaluation.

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

## Available Commands

The project provides several Poetry scripts for common tasks:

```bash
# Evaluation Commands
poetry run evaluate              # Run evaluation pipeline
poetry run continue-eval        # Continue from previous evaluation
poetry run aggregate           # Aggregate evaluation results
poetry run analyze            # Run analysis on results
poetry run generate-report    # Generate evaluation report

# Testing Commands
poetry run test-models        # Test basic model chat functionality
poetry run test-structured    # Test structured chat models
poetry run test-pipeline     # Run complete pipeline test

# Analysis Commands
poetry run analyze-scores    # Analyze evaluation scores
poetry run generate-random-annotations  # Generate random annotations for testing
```

Each command supports various options. Use `--help` for details:
```bash
poetry run evaluate --help
poetry run continue-eval --help
# etc.
```

## Configuration

The project uses a comprehensive configuration system combining YAML files and environment variables.

### Configuration Files

1. **Main Configuration** (`config/config.yaml`):
   - Project settings
   - Model configurations
   - API settings
   - Output and logging preferences

2. **Evaluation Configs** (`data/eval_configs/`):
   - Metric definitions
   - Evaluation techniques
   - Run-specific settings

3. **Technique Configs** (`data/technique_configs/`):
   - Method-specific configurations
   - Model mappings
   - Prompt configurations

4. **Environment Variables** (`.env`):
```ini
# Required API Keys
OPENAI_API_KEY=your-actual-openai-api-key
ANTHROPIC_API_KEY=your-actual-anthropic-api-key

# Optional: Organization ID for OpenAI (if you have one)
OPENAI_ORG_ID=your-org-id
```

### Evaluation Configuration

Evaluation configs specify which metrics to evaluate and how:

```yaml
version: 003
metrics_file_name: metrics_002
run_output_folder_path: output/eval_runs

metrics:
  task-is-clear:
    eval_techniques:
      - llm-as-a-judge/exercise-only-categorical/v001/gpt-4o-mini
  task-is-solvable:
    eval_techniques:
      - llm-as-a-judge/exercise-only-categorical/v001/gpt-4o-mini
```

Technique IDs follow the format:
- `method/prompt-type/version/model`
- Example: `llm-as-a-judge/exercise-only-categorical/v001/gpt-4o-mini`

### Using Configuration in Code

The configuration system provides both dot notation and dictionary-style access:

```python
from src.config import config

# Dot notation (recommended)
print(config.project.name)
print(config.models.default.temperature)

# Dictionary-style access
print(config["project"]["name"])
print(config["models"]["default"]["temperature"])

# Using get() with default values
debug_level = config.logging.console.get("level", "INFO")

# Checking for existence
if hasattr(config.models, "custom_settings"):
    custom_settings = config.models.custom_settings
```

### Best Practices

1. **Use Dot Notation**:
   ```python
   # Good: Clear and concise
   model_type = config.models.default.model_type

   # Less preferred: More verbose
   model_type = config["models"]["default"]["model_type"]
   ```

2. **Handle Optional Values**:
   ```python
   # Good: Provides default value
   timeout = config.api.get("timeout", 30)

   # Avoid: May raise AttributeError
   timeout = config.api.timeout
   ```

3. **Configuration Updates**:
   - Add new settings to appropriate config files
   - Document changes in comments
   - Use version numbers for breaking changes
   - Keep environment variables in `.env`

## Evaluation System

The project includes a comprehensive evaluation system for assessing programming exercises:

### Task Management

The evaluation system uses a task-based approach for processing evaluations:

1. **Task Creation**: Each evaluation technique creates tasks with unique IDs
2. **Task Processing**: Tasks are processed asynchronously in batches
3. **Result Aggregation**: Results are grouped by exercise and metric
4. **Progress Tracking**: Real-time progress updates with success rates

Features:
- Duplicate task detection
- Automatic task resumption
- Detailed error tracking
- Progress visualization
- Task status persistence

### Evaluation Flow

1. **Configuration Loading**:
   ```python
   from src.config import config
   from src.schemas.evaluation_schema import EvaluationConfig

   # Load evaluation config
   eval_config = EvaluationConfig.from_file("data/eval_configs/your_config.yaml")
   ```

2. **Task Creation**:
   ```python
   # Tasks are created for each exercise and metric
   task_ids = create_evaluation_tasks(
       exercises=exercises,
       metrics=eval_config.metrics,
       technique_configs=technique_configs
   )
   ```

3. **Task Processing**:
   ```python
   # Process tasks with progress tracking
   results = await task_manager.process_tasks(
       task_ids=task_ids,
       show_progress=True
   )
   ```

4. **Result Handling**:
   ```python
   # Results are automatically grouped and saved
   output = EvaluationOutput(
       results=results,
       metadata=run_metadata,
       errors=error_list
   )
   ```

### Output Structure

Results are organized in the `output/` directory:
```
output/
├── eval_runs/
│   ├── 2024-03-15_14-30-00/
│   │   ├── results.json       # Evaluation results
│   │   ├── failed_tasks.json  # Failed task details
│   │   └── metadata.json      # Run information
│   └── 2024-03-15_14-30-00_rerun/  # Continuation run
├── aggregated/
│   └── combined_results.json  # Aggregated results
└── analysis/
    └── analysis_results.json  # Analysis output
```

### Error Handling

The system provides comprehensive error handling:

1. **Task-Level Errors**:
   - Invalid input validation
   - API failures
   - Timeout issues
   - Model errors

2. **Run-Level Errors**:
   - Configuration issues
   - File system errors
   - Resource constraints

3. **Error Tracking**:
   - Detailed error messages
   - Stack traces for debugging
   - Error categorization
   - Failed task logging

### Continuing Evaluation

The `continue-eval` command provides several features:

1. **Task Recovery**:
   - Loads previous task states
   - Identifies incomplete tasks
   - Preserves successful results

2. **Configuration Validation**:
   - Checks metric compatibility
   - Validates technique configs
   - Ensures data consistency

3. **Progress Management**:
   - Shows completion percentage
   - Tracks success/failure rates
   - Estimates remaining time

4. **Result Integration**:
   - Merges new results
   - Updates run metadata
   - Maintains error logs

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
