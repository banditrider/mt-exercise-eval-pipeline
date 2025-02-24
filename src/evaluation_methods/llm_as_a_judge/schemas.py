"""Schema definitions for LLM-as-a-judge evaluation method."""

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

from src.schemas.evaluation_schema import BaseTechniqueConfig, TechniqueId


class LLMTechniqueId(TechniqueId):
    """Technique ID model for LLM-as-a-judge method.

    Format: llm-as-a-judge/prompt_type/prompt_version/model[/reasoning_effort]
    Example: llm-as-a-judge/exercise-only-categorical/v001/gpt-4o-mini
    Example with reasoning: llm-as-a-judge/exercise-only-categorical/v001/o3-mini/high
    """

    prompt_type: str = Field(
        ..., description="Type of prompt to use (corresponds to prompt subdirectory)"
    )
    prompt_version: str = Field(..., description="Version of the prompt to use")
    model: str = Field(..., description="LLM to use for evaluation")
    reasoning_effort: Optional[str] = Field(
        None, description="Optional reasoning effort setting (low/medium/high)"
    )

    @classmethod
    def parse(cls, technique_id: str) -> "LLMTechniqueId":
        """Parse an LLM technique ID string.

        Args:
            technique_id: The full technique identifier string

        Returns:
            LLMTechniqueId instance with parsed components

        Raises:
            ValueError: If the technique ID format is invalid
        """
        parts = technique_id.split("/")
        if len(parts) not in [4, 5]:
            raise ValueError(
                "LLM-as-a-judge technique_id must follow format: "
                "llm-as-a-judge/prompt_type/version/model[/reasoning_effort]"
                f" (got: {technique_id})"
            )

        return cls(
            method_name=parts[0],
            raw_id=technique_id,
            prompt_type=parts[1],
            prompt_version=parts[2],
            model=parts[3],
            reasoning_effort=parts[4] if len(parts) == 5 else None,
        )

    def validate(self) -> None:
        """Validate that this technique ID follows the LLM-as-a-judge format.

        Raises:
            ValueError: If the technique ID format is invalid
        """
        super().validate()

        if self.method_name != "llm-as-a-judge":
            raise ValueError(f"Invalid method name: {self.method_name}, expected: llm-as-a-judge")


class LLMTechniqueConfig(BaseTechniqueConfig):
    """Configuration for LLM-as-a-judge techniques."""

    prompt_id: str = Field(..., description="ID of the prompt template to use")
    model: str = Field(..., description="Model to use for evaluation")
    reasoning_effort: Optional[str] = Field(None, description="Optional reasoning effort setting")

    @classmethod
    def from_technique_id(cls, technique_id: str) -> "LLMTechniqueConfig":
        """Create a config from a technique ID.

        Args:
            technique_id: The technique identifier string

        Returns:
            LLMTechniqueConfig instance

        Raises:
            ValueError: If the technique ID is invalid
        """
        parsed = LLMTechniqueId.parse(technique_id)
        parsed.validate()

        # Convert dashes to underscores in prompt type for path
        prompt_type_path = parsed.prompt_type.replace("-", "_")

        # Construct prompt ID from type and version
        prompt_id = f"llm_as_a_judge/{prompt_type_path}/{parsed.prompt_version}.prompt"

        return cls(
            technique_id=technique_id,
            prompt_id=prompt_id,
            model=parsed.model,
            reasoning_effort=parsed.reasoning_effort,
        )


class LLMEvaluationResult(BaseModel):
    """Model for LLM evaluation results."""

    rating: int = Field(description="Raw rating value from the LLM")
    reasoning: str = Field(description="Reasoning behind the rating")
    additional_feedback: Optional[Dict[str, Any]] = Field(
        default=None, description="Any additional feedback from the LLM"
    )
