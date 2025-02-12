.PHONY: install format lint test coverage clean

install:
	poetry env use python3.13
	poetry install

format:
	poetry run black .
	poetry run isort .

lint:
	poetry run flake8 src tests
	poetry run mypy src tests

test:
	poetry run pytest

coverage:
	poetry run pytest --cov-report=html:output/coverage

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.pyd" -delete
	find . -type f -name ".coverage" -delete
	find . -type d -name "htmlcov" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -type d -name "dist" -exec rm -rf {} +
	find . -type d -name "build" -exec rm -rf {} +
	rm -rf output/coverage/

setup: install
	poetry run pre-commit install

check: format lint test
