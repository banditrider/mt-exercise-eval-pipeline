"""LLM-as-a-judge evaluation method implementation."""

from datetime import datetime
from typing import Any, Dict, Optional, Tuple, Union

from pydantic import BaseModel, Field

from src.evaluation_methods import EvaluationMethod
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

    async def _load_and_format_prompt(
        self, technique_config: Dict[str, Any], technique_data: Dict[str, Any]
    ) -> Tuple[str, str, Prompt]:
        """Load and format the prompt for evaluation.

        Args:
            technique_config: Configuration for the LLM technique
            technique_data: Data needed for prompt formatting

        Returns:
            Tuple of (prompt_id, formatted_prompt, prompt_object)

        Raises:
            ValueError: If prompt_id is missing from config or prompt loading fails
        """
        if "config" not in technique_config or "prompt_id" not in technique_config["config"]:
            raise ValueError("Missing prompt_id in technique configuration")

        prompt_id = technique_config["config"]["prompt_id"]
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

        return prompt_id, formatted_prompt, prompt

    async def _run_model(
        self,
        technique_config: Dict[str, Any],
        prompt_id: str,
        formatted_prompt: str,
        technique_data: Dict[str, Any],
    ) -> Tuple[Any, float, datetime]:
        """Run the model with the formatted prompt.

        Args:
            technique_config: Configuration for the LLM technique
            prompt_id: ID of the prompt being used
            formatted_prompt: Formatted prompt text
            technique_data: Data needed for model inputs

        Returns:
            Tuple of (model_response, duration_seconds, start_time)

        Raises:
            ValueError: If model configuration is invalid or model call fails
        """
        if "config" not in technique_config or "models" not in technique_config["config"]:
            raise ValueError("Missing model configuration")

        model = technique_config["config"]["models"][0]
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

            return result, duration, start_time
        except Exception as e:
            logger.error(f"Model call failed: {str(e)}")
            raise ValueError(f"Model call failed: {str(e)}")

    async def _prepare_metadata(
        self,
        prompt_id: str,
        formatted_prompt: str,
        model: str,
        duration: float,
        start_time: datetime,
        result: Any,
        evaluation_data: Dict[str, Any],
        technique_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Prepare metadata for the evaluation result.

        Args:
            prompt_id: ID of the prompt used
            formatted_prompt: Formatted prompt text
            model: Name of the model used
            duration: Duration of model call in seconds
            start_time: Start time of model call
            result: Raw model response
            evaluation_data: Parsed evaluation data
            technique_config: Configuration for the LLM technique

        Returns:
            Dictionary containing technique metadata
        """
        metadata = {
            "formatted_prompt": formatted_prompt,
            "prompt_id": prompt_id,
            "model": model,
            "evaluation_duration": duration,
            "evaluation_timestamp": start_time.isoformat(),
            "raw_response": str(result),
        }

        # Include raw LLM response for non-BaseModel results
        if not isinstance(result, BaseModel):
            metadata["llm_response"] = result

        # Include all evaluation data
        metadata.update(evaluation_data)

        # Add technique-specific configuration
        if technique_config.get("config", {}).get("retrieval"):
            metadata["retrieval_enabled"] = True
            logger.debug("Retrieval was enabled for this evaluation")

        return metadata

    async def _process_rating(
        self, evaluation_data: Dict[str, Any], metric_config: Dict[str, Any]
    ) -> Union[float, bool]:
        """Process the rating from evaluation data into a score.

        Args:
            evaluation_data: Parsed evaluation data containing rating
            metric_config: Configuration for the metric being evaluated

        Returns:
            Processed score (float or bool)

        Raises:
            ValueError: If rating is invalid or missing
        """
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
        technique_config: Dict[str, Any],
        exercise_data: Dict[str, Any],
        technique_data: Dict[str, Any],
        metric_config: Dict[str, Any],
    ) -> Tuple[Union[float, bool], Dict[str, Any]]:
        """Evaluate an exercise using an LLM as a judge.

        This method orchestrates the evaluation process by:
        1. Loading and formatting the prompt
        2. Running the model
        3. Processing the response
        4. Generating the final score and metadata

        Args:
            technique_config: Configuration for the LLM technique
            exercise_data: The exercise content to evaluate (not the full datapoint)
            technique_data: Data needed for prompt formatting and evaluation
            metric_config: Configuration for the metric being evaluated

        Returns:
            Tuple of (score, metadata)

        Raises:
            ValueError: If any step of the evaluation process fails
        """
        try:
            # Load and format prompt
            prompt_id, formatted_prompt, prompt = await self._load_and_format_prompt(
                technique_config, technique_data
            )

            # Run model
            result, duration, start_time = await self._run_model(
                technique_config, prompt_id, formatted_prompt, technique_data
            )

            # Parse result
            evaluation_data = result.model_dump() if isinstance(result, BaseModel) else result

            # Process rating into score
            score = await self._process_rating(evaluation_data, metric_config)

            # Prepare metadata
            metadata = await self._prepare_metadata(
                prompt_id=prompt_id,
                formatted_prompt=formatted_prompt,
                model=technique_config["config"]["models"][0],
                duration=duration,
                start_time=start_time,
                result=result,
                evaluation_data=evaluation_data,
                technique_config=technique_config,
            )

            return score, metadata

        except Exception as e:
            logger.error(f"Evaluation failed: {str(e)}")
            raise ValueError(f"Evaluation failed: {str(e)}")
