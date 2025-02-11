# Exercise Evaluation Pipeline

LLM-based evaluation framework for programming exercises.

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

5. Create a `.env` file based on `.env.example` and fill in your API keys:
   ```bash
   cp .env.example .env
   ```

6. Activate the virtual environment:
   ```bash
   poetry shell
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

## Configuration

The project uses environment variables for configuration. Copy `.env.example` to `.env` and adjust the values:

- `OPENAI_API_KEY`: Your OpenAI API key
- `ANTHROPIC_API_KEY`: Your Anthropic API key
- `DEFAULT_MODEL`: Default LLM model to use
- `TEMPERATURE`: Model temperature setting
- `MAX_TOKENS`: Maximum tokens for model responses
