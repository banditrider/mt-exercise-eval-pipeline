"""LLM-as-a-judge evaluation method implementation."""

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

from pydantic import BaseModel  # type: ignore

from src.evaluation_methods import EvaluationMethod
from src.schemas.dataset_schema import NumericalExercise, RadiobuttonExercise
from src.schemas.evaluation_schema import MethodMetadata
from src.schemas.prompt_schema import format_prompt, load_prompt
from src.utils.logger import get_logger
from src.utils.run_models import _old_run_prompt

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
        """
        # Extract exercise content
        exercise = exercise_data.get("exercise", None)
        if exercise is None:
            logger.error("Exercise content not found in exercise data")
            raise ValueError("Exercise content not found in exercise data")

        if not isinstance(exercise, (NumericalExercise, RadiobuttonExercise)):
            logger.error(f"Invalid exercise type: {type(exercise)}")
            raise ValueError("Exercise must be a NumericalExercise or RadiobuttonExercise")

        # Extract metric fields
        return {
            "exercise_string": exercise.to_string(),
            "metric_short_title": metric_config.get("short_title", ""),
            "metric_rating_guidelines": metric_config.get("rating", ""),
            "metric_examples": metric_config.get("examples", ""),
            "metric_rating_clarifications": metric_config.get(
                "rating_clarifications_and_guidelines", ""
            ),
        }

    async def _load_and_format_prompt(
        self, technique_id: str, technique_data: Dict[str, Any]
    ) -> str:
        """Load and format the prompt for evaluation.

        Args:
            technique_id: The technique identifier string
            technique_data: Data needed for prompt formatting

        Returns:
            Formatted prompt string

        Raises:
            ValueError: If prompt loading fails
        """
        config = self.get_config_from_technique_id(technique_id)
        prompt_id = config["config"]["prompt_id"]
        logger.debug(f"Loading prompt: {prompt_id}")

        try:
            prompt = load_prompt(prompt_id)
        except Exception as e:
            logger.error(f"Failed to load prompt {prompt_id}: {str(e)}")
            raise ValueError(f"Failed to load prompt {prompt_id}: {str(e)}")

        try:
            formatted_prompt = format_prompt(prompt, **technique_data)
            logger.debug(f"Formatted prompt:\n{formatted_prompt}")
        except Exception as e:
            logger.error(f"Failed to format prompt {prompt_id}: {str(e)}")
            raise ValueError(f"Failed to format prompt: {str(e)}")

        return formatted_prompt

    def _prepare_evaluation_details(
        self,
        formatted_prompt: str,
        prompt_id: str,
        model: str,
        duration: float,
        start_time: datetime,
        raw_response: Any,
        reasoning: str,
        rating: Union[float, bool],
        reason: str,
    ) -> Dict[str, Any]:
        """Prepare evaluation details for LLM-as-a-judge method.

        Args:
            formatted_prompt: The formatted prompt sent to the model
            prompt_id: ID of the prompt used
            model: Name of the model used
            duration: Duration of the evaluation in seconds
            start_time: Start time of the evaluation
            raw_response: Raw response from the model
            reasoning: Detailed reasoning for the rating
            rating: The rating value
            reason: Concise reason for the rating

        Returns:
            Dictionary containing evaluation details
        """
        return {
            "formatted_prompt": formatted_prompt,
            "prompt_id": prompt_id,
            "model": model,
            "evaluation_duration": duration,
            "evaluation_timestamp": start_time.isoformat(),
            "raw_response": str(raw_response),
            "reasoning": reasoning,
            "rating": rating,
            "reason": reason,
        }

    async def _run_model(
        self,
        technique_id: str,
        prompt_id: str,
        formatted_prompt: str,
        technique_data: Dict[str, Any],
        reasoning_effort_override: Optional[str] = None,
    ) -> List[Tuple[Any, float, datetime, str, Dict[str, Any]]]:
        """Run the model with the formatted prompt.

        Args:
            technique_id: The technique identifier string
            prompt_id: ID of the prompt being used
            formatted_prompt: Formatted prompt text
            technique_data: Data needed for model inputs
            reasoning_effort_override: Optional reasoning effort setting to override

        Returns:
            List of tuples, each containing (model_response, duration_seconds, start_time, model_name, evaluation_details)

        Raises:
            ValueError: If model call fails
        """
        config = self.get_config_from_technique_id(technique_id)
        model = config["config"]["model"]

        results = []
        logger.debug(f"Sending request to model {model}")
        start_time = datetime.now()
        try:
            # Use old function for now until prompts.py is updated
            result = await _old_run_prompt(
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
                rating = getattr(result, "rating", 0)
                reason = getattr(result, "reason", "")
            else:
                logger.debug(f"Raw model response:\n{result}")
                if isinstance(result, dict):
                    reasoning = result.get("reasoning", "")
                    rating = result.get("rating", 0)
                    reason = result.get("reason", "")
                else:
                    reasoning = str(result)
                    rating = 0
                    reason = "Unable to parse response"

            evaluation_details = self._prepare_evaluation_details(
                formatted_prompt=formatted_prompt,
                prompt_id=prompt_id,
                model=model,
                duration=duration,
                start_time=start_time,
                raw_response=result,
                reasoning=reasoning,
                rating=rating,
                reason=reason,
            )

            results.append((result, duration, start_time, model, evaluation_details))

        except Exception as exc:
            logger.error(f"Model {model} call failed: {str(exc)}")
            raise ValueError(f"Model {model} call failed: {str(exc)}")

        return results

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

        # Format prompt and run model
        formatted_prompt = await self._load_and_format_prompt(
            technique_meta.technique_id, technique_data
        )
        model_results = await self._run_model(
            technique_id=technique_meta.technique_id,
            prompt_id=prompt_id,
            formatted_prompt=formatted_prompt,
            technique_data=technique_data,
            reasoning_effort_override=reasoning_effort,
        )

        # Process results
        evaluation_results = []
        for _result, _duration, _start_time, _model_name, evaluation_details in model_results:
            # Extract score from evaluation details
            score = evaluation_details["rating"]
            evaluation_results.append((score, evaluation_details))

        return evaluation_results
