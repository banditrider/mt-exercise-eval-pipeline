"""Evaluation functionality for exercise evaluation pipeline."""

import json
import logging
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from pydantic import BaseModel

from src.config import config
from src.utils.logger import get_logger
from src.utils.paths import get_data_dir
from src.utils.prompts import format_prompt, load_prompt
from src.utils.run_models import run_prompt

logger = get_logger(__name__)


class MethodEvaluation(BaseModel):
    """Model for method evaluation results."""

    method_id: str
    score: float
    technique_metadata: Dict[str, Any]


class MetricResult(BaseModel):
    """Model for metric evaluation results."""

    metric_id: str
    method_evaluations: List[MethodEvaluation]


class ExerciseEvaluation(BaseModel):
    """Model for exercise evaluation results."""

    exercise_id: str
    metric_results: List[MetricResult]


class EvaluationError(BaseModel):
    """Model for evaluation errors."""

    exercise_id: str
    method_id: str
    error_message: str


class EvaluationRun(BaseModel):
    """Model for evaluation run results."""

    run_id: str
    timestamp: str
    num_exercises_in_dataset: int
    num_exercises_evaluated: int
    num_metrics_evaluated: int
    num_errors: int
    errors: List[EvaluationError]


class EvaluationOutput(BaseModel):
    """Model for complete evaluation output."""

    evaluation_run: EvaluationRun
    evaluation_config_reference: str
    technique_config_reference: str
    metrics_reference: str
    dataset_reference: str
    run_output_folder_path: str
    evaluations: List[ExerciseEvaluation]


def resolve_data_path(path: str) -> Path:
    """Resolve a path relative to the data directory.

    Args:
        path: Path relative to workspace or data directory

    Returns:
        Resolved absolute path
    """
    if path.startswith("data/"):
        # Remove data/ prefix if present
        path = path[5:]
    return get_data_dir() / path


def load_dataset(dataset_path: str) -> List[Dict[str, Any]]:
    """Load the dataset from a JSON file.

    Args:
        dataset_path: Path to the dataset JSON file

    Returns:
        List of exercises from the dataset
    """
    full_path = resolve_data_path(dataset_path)
    with open(full_path, "r") as f:
        return json.load(f)


def evaluate_exercise(
    exercise: Dict[str, Any],
    metric_methods: Dict[str, Dict[str, List[str]]],
    technique_config: Dict[str, Any],
    metrics_config: Dict[str, Any],
) -> Tuple[List[MetricResult], List[EvaluationError]]:
    """Evaluate a single exercise using the specified metrics and techniques.

    Args:
        exercise: Exercise data to evaluate
        metric_methods: Dictionary mapping metric IDs to evaluation techniques
        technique_config: Configuration for evaluation techniques
        metrics_config: Configuration for metrics

    Returns:
        Tuple of (metric results, errors)
    """
    metric_results: List[MetricResult] = []
    errors: List[EvaluationError] = []
    exercise_id = exercise.get("exercise_uuid") or exercise.get("id")

    logger.debug(f"Starting evaluation of exercise {exercise_id}")
    logger.debug(f"Number of metrics to evaluate: {len(metric_methods)}")

    for metric_id, method_config in metric_methods.items():
        method_evaluations: List[MethodEvaluation] = []

        # Get metric configuration
        metric_config = next(
            (m for m in metrics_config["metrics"] if m["metric_id"] == metric_id), None
        )
        if not metric_config:
            logger.warning(f"No configuration found for metric {metric_id}")
            continue

        logger.debug(f"Evaluating metric: {metric_id} ({metric_config['short_title']})")
        logger.debug(
            f"Number of evaluation techniques: {len(method_config.get('eval_techniques', []))}"
        )

        # Process each evaluation technique for this metric
        for technique_name in method_config.get("eval_techniques", []):
            technique_id = f"{technique_name}"
            try:
                # Get technique configuration
                technique = technique_config["techniques"].get(technique_name)
                if not technique:
                    raise ValueError(f"Technique {technique_name} not found in configuration")

                logger.debug(f"Using technique: {technique_name}")
                logger.debug(f"Model: {technique['config']['models'][0]}")

                # Get prompt configuration
                prompt_id = technique["config"]["prompt_id"]
                logger.debug(f"Loading prompt: {prompt_id}")
                prompt = load_prompt(prompt_id)

                # Prepare prompt inputs
                prompt_inputs = {
                    "exercise": exercise["exercise"],
                    "metric_short_title": metric_config["short_title"],
                    "metric_rating_guidelines": metric_config["rating"],
                    "metric_examples": metric_config["examples"],
                    "metric_rating_clarifications": metric_config[
                        "rating_clarifications_and_guidelines"
                    ],
                }

                # Format the prompt for metadata
                formatted_prompt = format_prompt(prompt, **prompt_inputs)
                logger.debug(f"Formatted prompt for {technique_name}:\n{formatted_prompt}")

                # Run evaluation
                logger.debug(f"Sending request to model {technique['config']['models'][0]}")
                start_time = datetime.now()
                result = run_prompt(
                    prompt_name=prompt_id,
                    prompt_inputs=prompt_inputs,
                    model_override=technique["config"]["models"][0],
                )
                end_time = datetime.now()
                duration = (end_time - start_time).total_seconds()
                logger.debug(f"Model response received in {duration:.2f} seconds")

                # Log the raw response for debugging
                if isinstance(result, BaseModel):
                    logger.debug(
                        f"Raw model response (BaseModel):\n{result.model_dump_json(indent=2)}"
                    )
                else:
                    logger.debug(f"Raw model response:\n{result}")

                # Parse result and prepare metadata
                technique_metadata: Dict[str, Any] = {
                    "formatted_prompt": formatted_prompt,
                    "prompt_id": prompt_id,
                    "model": technique["config"]["models"][0],
                    "evaluation_duration": duration,
                    "evaluation_timestamp": start_time.isoformat(),
                }

                if isinstance(result, BaseModel):
                    evaluation_data = result.model_dump()
                    logger.debug("Successfully parsed BaseModel response")
                    # Include the full model response in metadata
                    technique_metadata.update(evaluation_data)
                else:
                    try:
                        evaluation_data = json.loads(result)
                        logger.debug("Successfully parsed JSON response")
                    except json.JSONDecodeError as e:
                        logger.error(f"Failed to parse JSON response: {e}")
                        logger.debug(f"Invalid JSON response content:\n{result}")
                        raise ValueError(f"Invalid JSON response: {e}")

                    # For non-BaseModel responses, store the raw response
                    technique_metadata["llm_response"] = result
                    technique_metadata.update(evaluation_data)

                # Store the raw response for debugging
                technique_metadata["raw_response"] = str(result)

                # Convert rating to score (0 or 1 for boolean, or direct score)
                rating = evaluation_data.get("rating")
                if rating is None:
                    logger.error("Rating field missing from model response")
                    logger.debug(f"Response data: {json.dumps(evaluation_data, indent=2)}")
                    logger.debug(f"Raw response: {result}")
                    raise ValueError("Rating not found in evaluation result")

                # Convert rating based on metric type
                try:
                    # Ensure rating is an integer
                    if not isinstance(rating, int):
                        logger.error(f"Rating has invalid type: {type(rating)}")
                        logger.debug(f"Rating value: {rating}")
                        logger.debug(
                            f"Full evaluation data: {json.dumps(evaluation_data, indent=2)}"
                        )
                        raise ValueError(f"Invalid rating type: {type(rating)}, expected integer")

                    # Check if this is a checkbox metric
                    is_checkbox = metric_config.get("type") == "checkbox"

                    if is_checkbox:
                        # For checkbox metrics, convert to 0 or 1
                        if rating == 1:
                            score = True
                        elif rating == 0:
                            score = False
                        else:
                            logger.error(f"Invalid rating value for checkbox metric: {rating}")
                            logger.debug(f"Metric: {metric_id}")
                            logger.debug(
                                f"Full evaluation data: {json.dumps(evaluation_data, indent=2)}"
                            )
                            raise ValueError(
                                f"Invalid rating value for checkbox metric: {rating}, expected 0 or 1"
                            )
                    else:
                        # For non-checkbox metrics, use the rating value directly
                        score = float(rating)

                    logger.debug(
                        f"Converted rating '{rating}' to score {score} (checkbox metric: {is_checkbox})"
                    )
                except Exception as e:
                    logger.error(f"Failed to process rating '{rating}'")
                    logger.debug(f"Rating type: {type(rating)}")
                    logger.debug(f"Metric type: {metric_config.get('type')}")
                    logger.debug(f"Full evaluation data: {json.dumps(evaluation_data, indent=2)}")
                    raise ValueError(f"Invalid rating value: {rating}, error: {str(e)}")

                # Add any technique-specific configuration
                if technique.get("config", {}).get("retrieval"):
                    technique_metadata["retrieval_enabled"] = True
                    logger.debug("Retrieval was enabled for this evaluation")

                method_evaluations.append(
                    MethodEvaluation(
                        method_id=f"{technique_name}_{technique['config']['models'][0]}",
                        score=score,
                        technique_metadata=technique_metadata,
                    )
                )
                logger.debug(f"Successfully evaluated {technique_name} with score {score}")

            except Exception as e:
                error_msg = str(e)
                logger.error(f"Error evaluating {metric_id} with {technique_name}: {error_msg}")
                logger.debug(
                    f"Exercise content: {json.dumps(exercise.get('exercise', ''), indent=2)}"
                )

                # Get traceback if available
                tb_str = None
                if sys.exc_info()[2] is not None:
                    tb_str = "".join(traceback.format_exception(*sys.exc_info()))

                error_message = (
                    error_msg if tb_str is None else f"{error_msg}\n\nTraceback:\n{tb_str}"
                )

                errors.append(
                    EvaluationError(
                        exercise_id=exercise_id,
                        method_id=technique_id,
                        error_message=error_message,
                    )
                )

        if method_evaluations:
            metric_results.append(
                MetricResult(metric_id=metric_id, method_evaluations=method_evaluations)
            )
            logger.debug(f"Added {len(method_evaluations)} evaluations for metric {metric_id}")

    logger.debug(f"Completed evaluation of exercise {exercise_id}")
    logger.debug(f"Results: {len(metric_results)} metrics evaluated, {len(errors)} errors")
    return metric_results, errors


def run_evaluation(
    eval_config_path: str,
    max_exercises: Optional[int] = None,
    only_eval_metrics: Optional[List[str]] = None,
) -> EvaluationOutput:
    """Run an evaluation using the specified configuration.

    Args:
        eval_config_path: Path to the evaluation configuration file
        max_exercises: Maximum number of exercises to evaluate (overrides config)
        only_eval_metrics: List of metrics to evaluate (overrides config)

    Returns:
        Evaluation results
    """
    # Load evaluation configuration
    eval_config_file = resolve_data_path(eval_config_path)
    logger.debug(f"Loading evaluation config from: {eval_config_file}")
    with open(eval_config_file, "r") as f:
        eval_config = yaml.safe_load(f)

    # Load technique configuration
    technique_config_file = resolve_data_path(eval_config["technique_config_reference"])
    logger.debug(f"Loading technique config from: {technique_config_file}")
    with open(technique_config_file, "r") as f:
        technique_config = yaml.safe_load(f)

    # Load metrics configuration
    metrics_config_file = resolve_data_path(eval_config["metrics_reference"])
    logger.debug(f"Loading metrics config from: {metrics_config_file}")
    with open(metrics_config_file, "r") as f:
        metrics_config = json.load(f)

    # Load dataset
    dataset = load_dataset(eval_config["dataset_reference"])
    logger.debug(f"Loaded dataset with {len(dataset)} exercises")

    # Apply exercise limit from config or override
    max_exercises_to_evaluate = max_exercises
    if max_exercises_to_evaluate is None:
        max_exercises_to_evaluate = config.runs.max_exercises_to_evaluate
    if max_exercises_to_evaluate > 0:
        dataset = dataset[:max_exercises_to_evaluate]
        logger.debug(f"Limited dataset to {len(dataset)} exercises")

    # Filter metrics if specified
    metric_methods = eval_config["metric_methods"]
    if only_eval_metrics or config.runs.only_eval_metrics:
        metrics_to_evaluate = only_eval_metrics or config.runs.only_eval_metrics
        metric_methods = {k: v for k, v in metric_methods.items() if k in metrics_to_evaluate}
        logger.debug(f"Filtered to metrics: {list(metric_methods.keys())}")

    # Initialize results
    evaluations: List[ExerciseEvaluation] = []
    all_errors: List[EvaluationError] = []

    # Process each exercise
    for exercise in dataset:
        exercise_id = exercise.get("exercise_uuid") or exercise.get("id")
        logger.info(f"Evaluating exercise {exercise_id}")

        metric_results, errors = evaluate_exercise(
            exercise, metric_methods, technique_config, metrics_config
        )

        evaluations.append(
            ExerciseEvaluation(
                exercise_id=exercise_id,
                metric_results=metric_results,
            )
        )
        all_errors.extend(errors)

    # Create run metadata
    run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_path = Path(eval_config["run_output_folder_path"]) / f"{run_id}.json"

    evaluation_run = EvaluationRun(
        run_id=run_id,
        timestamp=datetime.now().isoformat(),
        num_exercises_in_dataset=len(dataset),
        num_exercises_evaluated=len(evaluations),
        num_metrics_evaluated=len(metric_methods),
        num_errors=len(all_errors),
        errors=all_errors,
    )

    # Log error summary if there were any errors
    if all_errors:
        logger.error(
            f"Evaluation completed with {len(all_errors)} errors. Check {output_path} for details."
        )
        error_counts: Dict[str, int] = {}
        for error in all_errors:
            error_type = (
                error.error_message.split(":")[0]
                if ":" in error.error_message
                else error.error_message
            )
            error_counts[error_type] = error_counts.get(error_type, 0) + 1

        logger.error("Error summary:")
        for error_type, count in error_counts.items():
            logger.error(f"  - {error_type}: {count} occurrences")
    else:
        logger.info("Evaluation completed successfully with no errors")

    # Create complete output
    return EvaluationOutput(
        evaluation_run=evaluation_run,
        evaluation_config_reference=eval_config_path,
        technique_config_reference=eval_config["technique_config_reference"],
        metrics_reference=eval_config["metrics_reference"],
        dataset_reference=eval_config["dataset_reference"],
        run_output_folder_path=eval_config["run_output_folder_path"],
        evaluations=evaluations,
    )
