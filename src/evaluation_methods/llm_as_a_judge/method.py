"""LLM-as-a-judge evaluation method implementation."""

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

from pydantic import BaseModel  # type: ignore

from src.evaluation_methods import EvaluationMethod
from src.schemas.dataset_schema import (
    MissingAttributeError,
    NumericalExercise,
    RadiobuttonExercise,
)
from src.schemas.evaluation_schema import MethodMetadata
from src.utils.logger import get_logger
from src.utils.run_prompts import run_prompt

from .schemas import LLMTechniqueId

logger = get_logger(__name__)


class LLMAsJudgeMethod(EvaluationMethod):
    """Implementation of the LLM-as-a-judge evaluation method.

    This method uses language models to evaluate exercises by prompting them
    with specific evaluation criteria and parsing their responses.
    """

    def validate_technique_id(self, technique_id: str) -> None:
        """Validate that a technique ID follows the LLM-as-a-judge format.

        The format must be: llm-as-a-judge/subtype/version/model[/reasoning_effort]
        Example: llm-as-a-judge/exercise-only-categorical/v001/gpt-4o-mini
        Example with reasoning: llm-as-a-judge/exercise-only-categorical/v001/o3-mini/high

        Args:
            technique_id: The full technique identifier string to validate.

        Raises:
            ValueError: If the technique ID doesn't follow the required format.
        """
        LLMTechniqueId.parse(technique_id).validate()

    def get_config_from_technique_id(self, technique_id: str) -> Dict[str, Any]:
        """Derive configuration from the technique ID.

        For LLM-as-a-judge, the technique ID format is:
        llm-as-a-judge/prompt_type/prompt_version/model[/reasoning_effort]

        This will generate a config with:
        - prompt_id: "{prompt_type}/{prompt_version}.prompt"
        - model: the specified model
        - reasoning_effort: optional reasoning effort setting

        Args:
            technique_id: The full technique identifier string.

        Returns:
            A dictionary containing the derived configuration.

        Raises:
            ValueError: If the technique ID is invalid.
        """
        # Validate format first
        parsed = LLMTechniqueId.parse(technique_id)
        parsed.validate()

        # Convert dashes to underscores in prompt type for path
        prompt_type_path = parsed.prompt_type.replace("-", "_")

        # Construct prompt ID from type and version
        prompt_id = f"llm_as_a_judge/{prompt_type_path}/{parsed.prompt_version}.prompt"

        config = {
            "config": {
                "prompt_id": prompt_id,
                "model": parsed.model,
            }
        }

        # Add reasoning_effort if specified
        if parsed.reasoning_effort:
            config["config"]["reasoning_effort"] = parsed.reasoning_effort

        return config

    def _prepare_technique_data(
        self, exercise_data: Dict[str, Any], metric_config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Prepare technique data from exercise data and metric config.

        Args:
            exercise_data: The exercise data dictionary.
            metric_config: The metric configuration dictionary.

        Returns:
            A dictionary containing the technique data needed for evaluation.

        Raises:
            MissingAttributeError: If a required dataset property is missing or None
        """
        # Initialize technique data with metric fields
        technique_data = {
            "metric_short_title": metric_config.get("short_title", ""),
            "metric_definition": metric_config.get("definition", ""),
            "metric_rating_guidelines": metric_config.get("rating", ""),
            "metric_examples": metric_config.get("examples", ""),
            "metric_rating_clarifications": metric_config.get(
                "rating_clarifications_and_guidelines", ""
            ),
        }

        # Get list of dataset properties needed by this metric
        dataset_properties_used = metric_config.get("dataset_properties_used", [])

        # Add required dataset properties to technique data
        for property_name in dataset_properties_used:
            value = exercise_data.get(property_name)

            if value is None:
                logger.debug(
                    f"Dataset property {property_name} not found in exercise data"
                )  # this is caught by the task_manager toset the respective task to SKIPPED
                raise MissingAttributeError(property_name)

            # Convert history to string representation
            if hasattr(value, "to_string"):
                technique_data[f"{property_name}_string"] = value.to_string()
            else:
                logger.warning(f"{property_name} does not have to_string method, using str()")
                technique_data[f"{property_name}_string"] = str(value)

        return technique_data

    async def _run_evaluation(
        self,
        technique_id: str,
        prompt_id: str,
        technique_data: Dict[str, Any],
        reasoning_effort_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the evaluation.

        Args:
            technique_id: The technique identifier string
            prompt_id: ID of the prompt being used
            technique_data: Data needed for model inputs
            reasoning_effort_override: Optional reasoning effort setting to override

        Returns:
            List of tuples, each containing (model_response, duration_seconds, start_time, model_name, evaluation_details)
        """
        config = self.get_config_from_technique_id(technique_id)
        model = config["config"]["model"]

        logger.debug(f"Sending request to model {model}")
        start_time = datetime.now()
        # Use new run_prompt function
        result, raw_response, formatted_prompt = await run_prompt(
            prompt_name=prompt_id,
            prompt_inputs=technique_data,
            model_override=model,
            reasoning_effort_override=reasoning_effort_override,
        )
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        logger.debug(f"Model response received in {duration:.2f} seconds")
        if isinstance(result, BaseModel):
            logger.debug(f"Raw model response (BaseModel):\n{result.model_dump_json(indent=2)}")
            reasoning = getattr(result, "reasoning", "")
            # Handle rating/score more carefully to preserve False values
            rating = getattr(result, "rating", None)
            if rating is None:
                rating = getattr(result, "score", None)
            reason = getattr(result, "reason", "")
        else:
            logger.debug(f"Raw model response:\n{result}")
            if isinstance(result, dict):
                reasoning = result.get("reasoning", "")
                # Handle rating/score more carefully to preserve False values
                rating = result.get("rating")
                if rating is None:
                    rating = result.get("score")
                reason = result.get("reason", "")
            else:
                reasoning = str(result)
                rating = None
                reason = "Unable to parse response"

        evaluation_details = {
            "prompt_id": prompt_id,
            "model": model,
            "start_time": start_time,
            "duration": duration,
            "raw_response": raw_response,
            "extracted_llm_call_result": result,
            "score": rating,
            "reasoning": reasoning,
            "reason": reason,
            "formatted_prompt": formatted_prompt,
        }

        return evaluation_details

    async def evaluate(
        self,
        technique_meta: MethodMetadata,
    ) -> List[Tuple[Union[float, bool], Dict[str, Any]]]:
        """Evaluate the exercise using LLM as a judge.

        Args:
            technique_meta: Metadata about the technique being used for evaluation.

        Returns:
            List of tuples, each containing (score, metadata) for each model result
        """
        # Load exercise and metric data
        exercise_data = self.load_exercise_data(technique_meta.exercise_id)
        metric_config = self.load_metric_config(
            technique_meta.metric_id, technique_meta.metrics_file_name
        )

        # Prepare technique data from exercise and metric
        technique_data = self._prepare_technique_data(exercise_data, metric_config)

        # Get configuration from technique ID
        config = self.get_config_from_technique_id(technique_meta.technique_id)
        prompt_id = config["config"]["prompt_id"]
        reasoning_effort = config["config"].get("reasoning_effort")
        evaluation_details = await self._run_evaluation(
            technique_id=technique_meta.technique_id,
            prompt_id=prompt_id,
            technique_data=technique_data,
            reasoning_effort_override=reasoning_effort,
        )

        # Extract score from evaluation details
        score = evaluation_details["score"]

        return [
            (score, evaluation_details)
        ]  # task manager expects list, but we only return one result per task for llm-as-a-judge
