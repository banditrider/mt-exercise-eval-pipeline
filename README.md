# Exercise Evaluation Pipeline

LLM-based evaluation framework for programming exercises.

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

   # Install required software
   sudo apt install software-properties-common -y

   # Add the Deadsnakes PPA
   sudo add-apt-repository ppa:deadsnakes/ppa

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
   ```

4. Install dependencies:
   ```bash
   poetry install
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

## Project Structure

The project follows a modern Python package structure:
```
exercise-eval/
├── src/                    # Source directory
│   └── exercise_eval/      # Main package
│       ├── __init__.py
│       ├── config.py       # Configuration management
│       └── utils/
│           └── ...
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
  file: "logs/app.log"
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

The configuration is available throughout the project with both dot notation and dictionary access:

```python
from exercise_eval import config

# Dot notation (recommended)
print(config.project.name)
print(config.models.default.temperature)
print(config.api.key)  # Automatically loaded from .env

# Dictionary-style access (alternative)
print(config["project"]["name"])
print(config["models"]["default"]["temperature"])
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

The project uses pre-commit hooks to ensure code quality before commits. To set up:

1. Install pre-commit in the development environment:
   ```bash
   poetry add pre-commit --group dev
   ```

2. Install the git hooks:
   ```bash
   poetry run pre-commit install
   ```

3. (Optional) Run against all files:
   ```bash
   poetry run pre-commit run --all-files
   ```

The pre-commit hooks will now run automatically on `git commit`, checking:
- Code formatting (black)
- Import sorting (isort)
- Linting (flake8)
- Type checking (mypy)
- YAML/TOML validation
- Common file issues (trailing whitespace, large files, etc.)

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

3. XML report (for CI/CD):
   ```bash
   poetry run pytest --cov-report=xml:output/coverage/coverage.xml
   ```

Coverage reports are stored in `output/coverage/` and are automatically generated when running tests.

#### Test Types

1. **Unit Tests** (`test_*.py`):
   - Use mocked configuration and dependencies
   - Fast and reliable
   - Don't make actual API calls
   - Good for testing business logic

2. **Integration Tests** (`test_integration.py`):
   - Use real configuration from `config.yaml` and `.env`
   - Make actual API calls
   - Test real-world scenarios
   - Require proper API keys and environment setup

#### Test Structure

- `tests/conftest.py`: Common test fixtures and configuration
- `tests/test_*.py`: Unit test files
- `tests/test_integration.py`: Integration tests

#### Writing Tests

1. **Unit Tests**: Use the mocked configuration fixtures:
   ```python
   def test_something(test_config_path, mock_env_vars):
       # Uses mocked configuration
       from exercise_eval import config
       assert config.project.name == "Test Project"
   ```

2. **Integration Tests**: Use the real configuration:
   ```python
   @pytest.mark.integration
   def test_real_api(real_config):
       # Uses real configuration and makes actual API calls
       from exercise_eval import config
       response = call_api(config.api.key)
       assert response.status == 200
   ```

3. **Best Practices**:
   - Mark integration tests with `@pytest.mark.integration`
   - Use mocked config for unit tests (faster, no API costs)
   - Use real config for integration tests (actual API calls)
   - Keep sensitive tests in integration suite
