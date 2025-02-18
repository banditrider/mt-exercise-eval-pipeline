"""LLM-as-a-judge evaluation method implementation."""

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

from pydantic import BaseModel, Field

from src.evaluation_methods import EvaluationMethod
from src.schemas.evaluation_schema import MethodEvaluation, MethodMetadata
from src.utils.exercise_formatting import exercise_to_string
from src.utils.logger import get_logger
from src.utils.prompts import Prompt, format_prompt, load_prompt
from src.utils.run_models import run_prompt

logger = get_logger(__name__)


class LLMEvaluationResult(BaseModel):
    """Model for LLM evaluation results."""

    rating: int = Field(description="Raw rating value from the LLM")
    reasoning: str = Field(description="Reasoning behind the rating")
    additional_feedback: Optional[Dict[str, Any]] = Field(
        default=None, description="Any additional feedback from the LLM"
    )


class LLMAsJudgeMethod(EvaluationMethod):
    """Implementation of the LLM-as-a-judge evaluation method.

    This method uses language models to evaluate exercises by prompting them
    with specific evaluation criteria and parsing their responses.
    """

    def validate_technique_id(self, technique_id: str) -> None:
        """Validate that a technique ID follows the LLM-as-a-judge format.

        The format must be: llm-as-a-judge/subtype/version/model
        Example: llm-as-a-judge/exercise-only-categorical/v001/gpt-4o-mini

        Args:
            technique_id: The full technique identifier string to validate.

        Raises:
            ValueError: If the technique ID doesn't follow the required format.
        """
        parts = self.parse_technique_id(technique_id)
        if len(parts) != 4:
            raise ValueError(
                "LLM-as-a-judge technique_id must follow format: "
                "llm-as-a-judge/subtype/version/model"
                f" (got: {technique_id})"
            )

        method, subtype, version, model = parts

        if method != "llm-as-a-judge":
            raise ValueError(f"Invalid method name: {method}, expected: llm-as-a-judge")

        if not version.startswith("v"):
            raise ValueError(f"Version must start with 'v' (got: {version})")

        try:
            int(version[1:])  # Validate version number
        except ValueError:
            raise ValueError(
                f"Version must be in format 'vNNN' where N is a number (got: {version})"
            )

    def get_config_from_technique_id(self, technique_id: str) -> Dict[str, Any]:
        """Derive configuration from the technique ID.

        For LLM-as-a-judge, the technique ID format is:
        llm-as-a-judge/subtype/version/model

        This will generate a config with:
        - prompt_id: "{subtype}/{version}.prompt"
        - model: the specified model

        Args:
            technique_id: The full technique identifier string.

        Returns:
            A dictionary containing the derived configuration.

        Raises:
            ValueError: If the technique ID is invalid.
        """
        # Validate format first
        self.validate_technique_id(technique_id)

        # Parse components
        _, subtype, version, model = self.parse_technique_id(technique_id)

        # Convert dashes to underscores in subtype for prompt path
        subtype_path = subtype.replace("-", "_")

        # Construct prompt ID from subtype and version
        prompt_id = f"llm_as_a_judge/{subtype_path}/{version}.prompt"

        return {
            "config": {
                "prompt_id": prompt_id,
                "model": model,
            }
        }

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

        # Extract metric fields
        return {
            "exercise_string": exercise_to_string(exercise),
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

    async def _run_model(
        self,
        technique_id: str,
        prompt_id: str,
        formatted_prompt: str,
        technique_data: Dict[str, Any],
    ) -> List[Tuple[Any, float, datetime, str]]:
        """Run the model with the formatted prompt.

        Args:
            technique_id: The technique identifier string
            prompt_id: ID of the prompt being used
            formatted_prompt: Formatted prompt text
            technique_data: Data needed for model inputs

        Returns:
            List of tuples, each containing (model_response, duration_seconds, start_time, model_name)

        Raises:
            ValueError: If model call fails
        """
        config = self.get_config_from_technique_id(technique_id)
        model = config["config"]["model"]

        results = []
        logger.debug(f"Sending request to model {model}")
        start_time = datetime.now()
        try:
            result = await run_prompt(
                prompt_name=prompt_id,
                prompt_inputs=technique_data,
                model_override=model,
            )
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()

            logger.debug(f"Model response received in {duration:.2f} seconds")
            if isinstance(result, BaseModel):
                logger.debug(f"Raw model response (BaseModel):\n{result.model_dump_json(indent=2)}")
            else:
                logger.debug(f"Raw model response:\n{result}")

            results.append((result, duration, start_time, model))

        except Exception as e:
            logger.error(f"Model {model} call failed: {str(e)}")
            raise ValueError(f"Model {model} call failed: {str(e)}")

        return results

    def _prepare_metadata(
        self,
        technique_id: str,
        technique_data: Dict[str, Any],
        model_name: str,
        duration: float,
        start_time: datetime,
    ) -> Dict[str, Any]:
        """Prepare metadata for the evaluation result.

        Args:
            technique_id: The technique identifier string
            technique_data: Data needed for model inputs
            model_name: Name of the model used
            duration: Duration of the model call in seconds
            start_time: Start time of the model call

        Returns:
            Dictionary containing metadata about the evaluation
        """
        config = self.get_config_from_technique_id(technique_id)
        return {
            "model": model_name,
            "duration": duration,
            "start_time": start_time.isoformat(),
            "technique_id": technique_id,
            "technique_config": config,
            "technique_data": technique_data,
        }

    async def _process_rating(
        self, evaluation_data: Union[Dict[str, Any], BaseModel], metric_config: Dict[str, Any]
    ) -> Union[float, bool]:
        """Process the rating from evaluation data into a score.

        Args:
            evaluation_data: Parsed evaluation data containing rating (either dict or Pydantic model)
            metric_config: Configuration for the metric being evaluated

        Returns:
            Processed score (float or bool)

        Raises:
            ValueError: If rating is invalid or missing
        """
        # Handle both dictionary and Pydantic model inputs
        if isinstance(evaluation_data, BaseModel):
            rating = getattr(evaluation_data, "rating", None)
        else:
            rating = evaluation_data.get("rating")

        if rating is None:
            logger.error("Rating field missing from model response")
            raise ValueError("Rating not found in evaluation result")

        if not isinstance(rating, int):
            logger.error(f"Rating has invalid type: {type(rating)}")
            raise ValueError(f"Invalid rating type: {type(rating)}, expected integer")

        is_checkbox = metric_config.get("type") == "checkbox"
        if is_checkbox:
            if rating == 1:
                score = True
            elif rating == 0:
                score = False
            else:
                logger.error(f"Invalid rating value for checkbox metric: {rating}")
                raise ValueError(
                    f"Invalid rating value for checkbox metric: {rating}, expected 0 or 1"
                )
        else:
            score = float(rating)

        logger.debug(
            f"Converted rating '{rating}' to score {score} (checkbox metric: {is_checkbox})"
        )
        return score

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

        # Format prompt and run model
        formatted_prompt = await self._load_and_format_prompt(
            technique_meta.technique_id, technique_data
        )
        model_results = await self._run_model(
            technique_id=technique_meta.technique_id,
            prompt_id=prompt_id,
            formatted_prompt=formatted_prompt,
            technique_data=technique_data,
        )

        # Process results
        evaluation_results = []
        for result, duration, start_time, model_name in model_results:
            metadata = self._prepare_metadata(
                technique_id=technique_meta.technique_id,
                technique_data=technique_data,
                model_name=model_name,
                duration=duration,
                start_time=start_time,
            )

            score = await self._process_rating(result, metric_config)
            evaluation_results.append((score, metadata))

        return evaluation_results
