"""Schema definitions for evaluation configuration files."""

from pathlib import Path
from typing import Dict, List, Optional, Set, Union

from pydantic import BaseModel, Field, field_validator

from src.utils.paths import get_data_dir


class MethodEvaluationConfig(BaseModel):
    """Configuration for a metric's evaluation methods.

    This model defines which evaluation techniques should be used to evaluate a specific metric.
    Each metric can have multiple evaluation techniques, and each technique is identified by a unique ID.
    The technique ID format and configuration is specific to each evaluation method.
    """

    eval_techniques: List[str] = Field(
        ...,
        description="List of technique IDs to use for evaluating this metric",
    )

    def get_techniques_by_prefix(self, prefix: str) -> List[str]:
        """Get all techniques that start with a specific prefix.

        Args:
            prefix: The prefix to filter by (e.g., 'llm-as-a-judge/')

        Returns:
            List of matching technique IDs
        """
        return [t for t in self.eval_techniques if t.startswith(prefix)]


class EvaluationConfig(BaseModel):
    """Root model for evaluation configuration files."""

    version: str = Field(..., description="Version of the evaluation config")
    diff_from_last_version: Optional[str] = Field(
        None, description="Description of changes from the previous version"
    )
    metrics_file_name: str = Field(
        ..., description="Name of the metrics file to use (without extension)"
    )
    run_output_folder_path: str = Field(
        ..., description="Path where evaluation results should be saved"
    )
    method_evaluation_configs: Dict[str, MethodEvaluationConfig] = Field(
        ...,
        description="Mapping of metric IDs to their evaluation method configurations",
        alias="metric_methods",  # For backward compatibility with existing config files
    )

    @field_validator("version", mode="before")
    @classmethod
    def convert_version_to_string(cls, v: Union[str, int, float]) -> str:
        """Convert numeric version values to strings.

        Args:
            v: The version value from the config file

        Returns:
            String representation of the version
        """
        return str(v)

    @property
    def name(self) -> str:
        """Get the name of this config (e.g., 'eval_config_002')."""
        return f"eval_config_{self.version}"

    @property
    def output_path(self) -> Path:
        """Get the full path where evaluation results should be saved."""
        return Path(self.run_output_folder_path)

    @property
    def metrics(self) -> Set[str]:
        """Get the set of all metric IDs in this config."""
        return set(self.method_evaluation_configs.keys())

    @classmethod
    def load(cls, config_name: str) -> "EvaluationConfig":
        """Load an evaluation config from file.

        Args:
            config_name: Name of the config file (e.g., 'eval_config_002')

        Returns:
            Loaded evaluation config

        Raises:
            FileNotFoundError: If the config file doesn't exist
            ValueError: If the config file is invalid
        """
        import yaml

        # Get config path
        config_path = get_data_dir() / "eval_configs" / f"{config_name}.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"Evaluation config not found: {config_path}")

        # Load and parse config
        with open(config_path, "r") as f:
            try:
                data = yaml.safe_load(f)
                return cls.model_validate(data)
            except Exception as e:
                raise ValueError(f"Invalid evaluation config: {e}")

    def get_techniques_for_metric(self, metric_id: str) -> List[str]:
        """Get all evaluation techniques configured for a metric.

        Args:
            metric_id: ID of the metric to get techniques for

        Returns:
            List of technique IDs

        Raises:
            KeyError: If the metric ID is not found in the config
        """
        if metric_id not in self.method_evaluation_configs:
            raise KeyError(f"Metric {metric_id} not found in config")
        return self.method_evaluation_configs[metric_id].eval_techniques

    def get_techniques_by_prefix(self, prefix: str) -> Dict[str, List[str]]:
        """Get all techniques that start with a specific prefix, grouped by metric.

        Args:
            prefix: The prefix to filter by (e.g., 'llm-as-a-judge/')

        Returns:
            Dictionary mapping metric IDs to their matching technique IDs
        """
        result = {}
        for metric_id, method_config in self.method_evaluation_configs.items():
            techniques = method_config.get_techniques_by_prefix(prefix)
            if techniques:
                result[metric_id] = techniques
        return result

    def filter_metrics(self, only_metrics: Optional[List[str]] = None) -> "EvaluationConfig":
        """Create a new config with only the specified metrics.

        Args:
            only_metrics: List of metric IDs to keep. If None, returns a copy of the original config.

        Returns:
            New EvaluationConfig with only the specified metrics
        """
        if not only_metrics:
            return self.model_copy(deep=True)

        filtered_methods = {
            k: v for k, v in self.method_evaluation_configs.items() if k in only_metrics
        }

        return self.model_copy(update={"method_evaluation_configs": filtered_methods})

    def get_all_metrics_present(self) -> List[str]:
        """Get a sorted list of all metrics present in this config.

        Returns:
            Sorted list of metric IDs
        """
        return sorted(list(self.metrics))
