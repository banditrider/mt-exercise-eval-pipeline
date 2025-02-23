"""Functionality for generating batch input files."""

import json
from pathlib import Path
from typing import Any, Dict, List

from src.batch.logger import batch_logger
from src.batch.schemas import BatchRequest
from src.evaluation_methods.llm_as_a_judge import LLMAsJudgeMethod


async def format_messages(prompt: str) -> List[Dict[str, str]]:
    """Format a prompt string into the messages format required by OpenAI.

    Args:
        prompt: The formatted prompt string

    Returns:
        List of message dictionaries in the OpenAI chat format
    """
    return [
        {"role": "system", "content": "You are an expert evaluator of Physics practice exercises."},
        {"role": "user", "content": prompt},
    ]


async def generate_batch_requests(
    metric_id: str,
    exercises: List[Dict[str, Any]],
    techniques: List[str],
    output_path: Path,
    metrics_file_name: str,
) -> int:
    """Generate a JSONL file containing batch requests for a metric.

    Args:
        metric_id: ID of the metric being evaluated
        exercises: List of exercise data dictionaries
        techniques: List of technique IDs to use
        output_path: Where to save the JSONL file
        metrics_file_name: Name of the metrics file (e.g., 'metrics_002')

    Returns:
        Number of requests generated

    Raises:
        ValueError: If request generation fails
    """
    batch_logger.info(
        f"Generating batch requests for metric {metric_id} with {len(exercises)} exercises "
        f"and {len(techniques)} techniques"
    )

    # Initialize LLM-as-judge method
    llm_judge = LLMAsJudgeMethod()
    request_count = 0

    try:
        with open(output_path, "w", encoding="utf-8") as f:
            for exercise in exercises:
                # Get exercise ID
                exercise_id = exercise.get("exercise_id") or exercise.get(
                    "exercise_uuid"
                )  # Will be mapped by alias
                if not exercise_id:
                    batch_logger.warning(f"No exercise ID found in exercise: {exercise}")
                    continue

                for technique_id in techniques:
                    try:
                        # Get technique configuration
                        config = llm_judge.get_config_from_technique_id(technique_id)
                        model = config["config"]["model"]

                        # Prepare technique data
                        technique_data = llm_judge._prepare_technique_data(
                            exercise_data=exercise,
                            metric_config=llm_judge.load_metric_config(
                                metric_id, metrics_file_name
                            ),
                        )

                        # Format prompt
                        prompt = await llm_judge._load_and_format_prompt(
                            technique_id=technique_id, technique_data=technique_data
                        )

                        # Create messages
                        messages = await format_messages(prompt)

                        # Create request
                        custom_id = f"{exercise_id}_{metric_id}_{technique_id}"
                        request = BatchRequest(
                            custom_id=custom_id,
                            body={
                                "model": model,
                                "messages": messages,
                                "max_tokens": 1000,  # TODO: Make configurable
                            },
                        )

                        # Write to file
                        f.write(request.model_dump_json() + "\n")
                        request_count += 1

                    except Exception as e:
                        batch_logger.error(
                            f"Failed to generate request for exercise {exercise_id} "
                            f"with technique {technique_id}: {str(e)}"
                        )
                        continue

    except Exception as e:
        batch_logger.error(f"Failed to generate batch requests: {str(e)}")
        raise ValueError(f"Failed to generate batch requests: {str(e)}")

    batch_logger.info(f"Generated {request_count} batch requests")
    return request_count
