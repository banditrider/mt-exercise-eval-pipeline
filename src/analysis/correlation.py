"""Correlation analysis for annotations."""

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, TypedDict, Union, cast

import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score

from src.analysis.base import AnalysisStep
from src.config import config
from src.schemas.automated_annotations_schema import Annotations
from src.schemas.metrics_schema import (
    METRIC_TYPE_MAPPING,
    BloomLevel,
    DifficultyLevel,
    ExerciseRelevance,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class BooleanCorrelation(TypedDict):
    """Results of boolean correlation analysis."""

    agreement: float
    phi: float
    kappa: float
    metadata: Dict[str, str]


class OrdinalCorrelation(TypedDict):
    """Results of ordinal correlation analysis."""

    # Basic agreement metrics
    agreement: float  # Exact match percentage
    weighted_kappa: float  # Cohen's Kappa with quadratic weights

    # Correlation coefficients
    spearman: float  # Spearman's rank correlation
    kendall: float  # Kendall's tau
    pearson: float  # Pearson's correlation

    # Error metrics
    mae: float  # Mean Absolute Error
    rmse: float  # Root Mean Square Error

    # Confidence intervals (95%)
    spearman_ci: tuple[float, float]  # Confidence interval for Spearman's correlation

    # Additional information
    metadata: Dict[str, str]


class CorrelationResult(TypedDict):
    """Results of correlation analysis for all metrics."""

    boolean_metrics: Dict[str, Dict[str, BooleanCorrelation]]
    ordinal_metrics: Dict[str, Dict[str, OrdinalCorrelation]]


class CorrelationAnalysis(AnalysisStep[CorrelationResult]):
    """Compute correlations between expert and non-expert annotations."""

    def __init__(self):
        """Initialize the correlation analysis."""
        self.expert_id = config.evaluation.analysis.steps.correlation.expert_technique_id

    def _compute_boolean_correlation(
        self, expert_values: List[bool], other_values: List[bool], metric_id: str
    ) -> BooleanCorrelation:
        """Compute correlation metrics for boolean values.

        Args:
            expert_values: List of expert's boolean values
            other_values: List of non-expert's boolean values
            metric_id: ID of the metric being analyzed

        Returns:
            Dictionary containing:
            - agreement: Percentage agreement
            - phi: Phi coefficient (correlation for binary variables)
            - kappa: Cohen's kappa
            - metadata: Information about edge cases and warnings
        """
        metadata: Dict[str, str] = {}

        if not expert_values or not other_values:
            return {
                "agreement": 0.0,
                "phi": 0.0,
                "kappa": 0.0,
                "metadata": {"warning": "No values available for correlation"},
            }

        # Convert to numpy arrays for easier computation
        expert_arr = np.array(expert_values, dtype=bool)
        other_arr = np.array(other_values, dtype=bool)

        # Calculate agreement
        agreement = np.mean(expert_arr == other_arr) * 100

        # Check for single label case and data distribution
        unique_expert = np.unique(expert_arr)
        unique_other = np.unique(other_arr)

        # Log data distribution
        expert_dist = {str(val): np.mean(expert_arr == val) * 100 for val in [True, False]}
        other_dist = {str(val): np.mean(other_arr == val) * 100 for val in [True, False]}
        metadata["expert_distribution"] = (
            f"True: {expert_dist['True']:.1f}%, False: {expert_dist['False']:.1f}%"
        )
        metadata["other_distribution"] = (
            f"True: {other_dist['True']:.1f}%, False: {other_dist['False']:.1f}%"
        )

        if len(unique_expert) == 1 or len(unique_other) == 1:
            metadata["warning"] = (
                "Single label case detected - correlation measures may be unreliable"
            )
            logger.info(
                f"Single label case detected in correlation computation for metric '{metric_id}':\n"
                f"Expert values: {metadata['expert_distribution']}\n"
                f"Other values: {metadata['other_distribution']}"
            )
            # For single label cases, return agreement but set correlation measures to None
            return {
                "agreement": agreement,
                "phi": None,
                "kappa": None,
                "metadata": metadata,
            }

        # Calculate phi coefficient with explicit labels
        try:
            confusion_matrix = stats.contingency.crosstab(
                expert_arr,
                other_arr,
                levels=[np.array([False, True])]
                * 2,  # Explicitly specify both False and True labels
            )[1]
            phi = stats.contingency.association(confusion_matrix, method="pearson")
            metadata["confusion_matrix"] = str(confusion_matrix.tolist())
        except ValueError as e:
            phi = None
            metadata["phi_error"] = str(e)
            logger.info(f"Could not compute phi coefficient: {e}")

        # Calculate Cohen's kappa with explicit labels
        try:
            kappa = cohen_kappa_score(
                expert_arr,
                other_arr,
                labels=[False, True],  # Explicitly specify both False and True labels
            )
        except ValueError as e:
            kappa = None
            metadata["kappa_error"] = str(e)
            logger.info(f"Could not compute kappa: {e}")

        return {
            "agreement": agreement,
            "phi": phi if phi is not None else 0.0,
            "kappa": kappa if kappa is not None else 0.0,
            "metadata": metadata,
        }

    def _compute_ordinal_correlation(
        self, expert_values: List[Any], other_values: List[Any], metric_type: Any
    ) -> OrdinalCorrelation:
        """Compute correlation for ordinal values.

        Args:
            expert_values: List of expert values
            other_values: List of other values
            metric_type: The enum type

        Returns:
            Dictionary containing correlation metrics
        """

        # Convert enum instances to their numeric values for correlation
        def to_numeric(values: List[Any], metric_type: Any) -> List[Optional[int]]:
            """Convert enum instances to their numeric values for correlation.

            Args:
                values: List of values to convert
                metric_type: The enum type

            Returns:
                List of numeric values, with None for invalid/special values
            """
            # Get all valid annotation values without filtering by isdigit()
            valid_annotation_values = set()
            if hasattr(metric_type, 'get_valid_annotation_values'):
                valid_annotation_values = metric_type.get_valid_annotation_values()
            
            # Log warning if no valid values were found
            if not valid_annotation_values:
                logger.warning(f"No valid annotation values found for metric type {metric_type.__name__}")
            else:
                logger.debug(f"Found {len(valid_annotation_values)} valid annotation values for {metric_type.__name__}: {valid_annotation_values}")
            
            # Log the raw values being processed
            logger.debug(f"Raw values for {metric_type.__name__}: {[v.value if hasattr(v, 'value') else v for v in values[:10]]}")
            
            # Create a mapping from all valid annotation values to indices for numerical operations
            # This ensures we can handle non-digit values like "nA" in correlations
            # Sort the values to ensure consistent mapping
            sorted_values = sorted(valid_annotation_values)
            value_to_index = {val: idx for idx, val in enumerate(sorted_values)}
            
            # Convert values using the mapping
            numeric_values: List[Optional[int]] = []
            for v in values:
                # Handle both direct string values and objects with a value attribute
                if hasattr(v, "value"):
                    value = v.value
                else:
                    value = str(v)  # Convert to string if it's a direct value
                
                if value in valid_annotation_values:
                    # Use the index from our mapping for consistent numerical representation
                    numeric_values.append(value_to_index[value])
                else:
                    logger.debug(f"  - Value filtered: {value} (not in {valid_annotation_values})")
                    numeric_values.append(None)
            
            # Log conversion results
            total = len(values)
            valid = sum(1 for v in numeric_values if v is not None)
            logger.debug(f"Conversion results: {valid}/{total} valid values ({valid/total*100 if total > 0 else 0:.1f}%)")
            logger.debug(f"Mapping used: {value_to_index}")
            
            return numeric_values, value_to_index

        # Convert to numeric values and get the value mapping
        expert_numeric, value_mapping = to_numeric(expert_values, metric_type)
        other_numeric, _ = to_numeric(other_values, metric_type)

        # Filter out None values
        valid_pairs = [
            (e, o) for e, o in zip(expert_numeric, other_numeric) if e is not None and o is not None
        ]

        if not valid_pairs:
            return {
                "agreement": 0.0,
                "weighted_kappa": 0.0,
                "spearman": 0.0,
                "kendall": 0.0,
                "pearson": 0.0,
                "mae": float("inf"),
                "rmse": float("inf"),
                "spearman_ci": (0.0, 0.0),
                "metadata": {
                    "total_pairs": str(len(expert_values)),
                    "valid_pairs": "0",
                    "warning": "No valid numeric pairs found",
                    "value_mapping": str(value_mapping),
                },
            }

        # Create a second filtered list that excludes 'nA' values for correlation and error metrics
        na_index = value_mapping.get('nA', None)
        correlation_pairs = [(e, o) for e, o in valid_pairs if e != na_index and o != na_index] if na_index is not None else valid_pairs
        
        # Statistics about excluded 'nA' values
        na_excluded_count = len(valid_pairs) - len(correlation_pairs) if na_index is not None else 0
        
        # Extract valid pairs for agreement calculations (including 'nA')
        expert_valid, other_valid = zip(*valid_pairs)
        expert_array = np.array(expert_valid)
        other_array = np.array(other_valid)
        
        # Extract pairs for correlation calculations (excluding 'nA')
        correlation_expert = []
        correlation_other = []
        if correlation_pairs:
            correlation_expert, correlation_other = zip(*correlation_pairs)
        
        # Get all valid annotation values for this metric type
        valid_annotation_values = set()
        if hasattr(metric_type, 'get_valid_annotation_values'):
            try:
                # Get all valid annotation values (no longer filtering by isdigit)
                valid_annotation_values = metric_type.get_valid_annotation_values()
            except (ValueError, AttributeError) as e:
                logger.debug(f"Could not get valid annotation values for {metric_type}: {e}")

        # Analyze data distribution
        metadata = {
            "total_pairs": str(len(expert_values)),
            "valid_pairs": str(len(valid_pairs)),
            "correlation_pairs": str(len(correlation_pairs)),
            "expert_unique_values": str(sorted(set(expert_valid))),
            "other_unique_values": str(sorted(set(other_valid))),
            "expert_distribution": str(dict(zip(*np.unique(expert_array, return_counts=True)))),
            "other_distribution": str(dict(zip(*np.unique(other_array, return_counts=True)))),
            "value_mapping": str(value_mapping),
        }
        
        # Add metadata about 'nA' handling
        if na_index is not None:
            metadata["na_handling_agreement"] = "nA values are treated as a distinct category for agreement calculations"
            metadata["na_handling_correlation"] = "nA values are excluded from correlation coefficient calculations"
            metadata["na_handling_error"] = "nA values are excluded from MAE and RMSE calculations"
            
            if na_excluded_count > 0:
                metadata["na_excluded_count"] = f"{na_excluded_count} pairs containing 'nA' values excluded from correlation/error calculations"
                metadata["na_excluded_percentage"] = f"{na_excluded_count/len(valid_pairs)*100:.1f}% of valid pairs"

        # Add information about all valid values for this metric type
        if valid_annotation_values:
            metadata["valid_annotation_values"] = str(sorted(valid_annotation_values))

        # Check for single value case
        unique_expert = len(set(expert_valid))
        unique_other = len(set(other_valid))

        if unique_expert == 1 or unique_other == 1:
            logger.info(
                f"Single value case detected in ordinal correlation:\n"
                f"Expert values: {metadata['expert_distribution']}\n"
                f"Other values: {metadata['other_distribution']}"
            )
            metadata["warning"] = (
                "Single value case detected - correlation measures may be unreliable"
            )

            # Calculate basic agreement
            agreement = np.mean(expert_array == other_array) * 100

            # For single value cases, return agreement but set correlation measures to 0.0 (not None)
            # This ensures type consistency with the TypedDict definition
            metadata["note"] = "Correlation coefficients set to 0.0 for single value case"
            metadata["mae_rmse_note"] = "MAE/RMSE calculations use mapped indices, not original values"
            
            # If values are the same, error measures are 0, otherwise calculate based on indices
            if expert_array[0] == other_array[0]:
                mae_value = 0.0
                rmse_value = 0.0
            else:
                mae_value = float(abs(expert_array[0] - other_array[0]))
                rmse_value = float(abs(expert_array[0] - other_array[0]))

            return {
                "agreement": float(agreement),
                "weighted_kappa": 0.0,  # Changed from None to 0.0
                "spearman": 0.0,        # Changed from None to 0.0
                "kendall": 0.0,         # Changed from None to 0.0
                "pearson": 0.0,         # Changed from None to 0.0
                "mae": mae_value,
                "rmse": rmse_value,
                "spearman_ci": (0.0, 0.0),  # Changed from (None, None) to (0.0, 0.0)
                "metadata": metadata,
            }

        # Handle case where we have valid pairs but all contain 'nA' values
        if not correlation_pairs and valid_pairs:
            # Calculate agreement (which includes 'nA')
            agreement = np.mean(expert_array == other_array) * 100
            
            # Add warning about correlation calculations
            metadata["correlation_warning"] = "All valid pairs contained 'nA' values, correlation coefficients could not be calculated"
            
            return {
                "agreement": float(agreement),
                "weighted_kappa": 0.0,
                "spearman": 0.0,
                "kendall": 0.0,
                "pearson": 0.0,
                "mae": float("inf"),
                "rmse": float("inf"),
                "spearman_ci": (0.0, 0.0),
                "metadata": metadata,
            }

        try:
            # Basic agreement - calculated from valid_pairs (including 'nA')
            agreement = np.mean(expert_array == other_array) * 100

            # Compute weighted kappa with quadratic weights and explicit labels - calculated from valid_pairs (including 'nA')
            try:
                unique_labels = sorted(set(np.concatenate([expert_array, other_array])))
                weighted_kappa = cohen_kappa_score(
                    expert_valid, other_valid, weights="quadratic", labels=unique_labels
                )
            except Exception as e:
                logger.debug(f"Could not compute weighted kappa: {e}")
                weighted_kappa = None

            # Correlation coefficients with better error handling - calculated from correlation_pairs (excluding 'nA')
            try:
                spearman, spearman_p = stats.spearmanr(correlation_expert, correlation_other)
                metadata["spearman_p"] = f"{spearman_p:.4f}"
            except Exception as e:
                logger.debug(f"Could not compute Spearman correlation: {e}")
                spearman, spearman_p = None, None

            try:
                kendall, kendall_p = stats.kendalltau(correlation_expert, correlation_other)
                metadata["kendall_p"] = f"{kendall_p:.4f}"
            except Exception as e:
                logger.debug(f"Could not compute Kendall correlation: {e}")
                kendall, kendall_p = None, None

            try:
                pearson, pearson_p = stats.pearsonr(correlation_expert, correlation_other)
                metadata["pearson_p"] = f"{pearson_p:.4f}"
            except Exception as e:
                logger.debug(f"Could not compute Pearson correlation: {e}")
                pearson, pearson_p = None, None

            # Error metrics - calculated from correlation_pairs (excluding 'nA')
            if correlation_pairs:
                correlation_expert_array = np.array(correlation_expert)
                correlation_other_array = np.array(correlation_other)
                mae = np.mean(np.abs(correlation_expert_array - correlation_other_array))
                rmse = np.sqrt(np.mean((correlation_expert_array - correlation_other_array) ** 2))
            else:
                mae = float("inf")
                rmse = float("inf")

            # Compute confidence interval for Spearman correlation
            if spearman is not None:
                try:
                    n = len(correlation_pairs)
                    z = np.arctanh(spearman)
                    se = 1 / np.sqrt(n - 3)
                    z_ci = stats.norm.interval(0.95, loc=z, scale=se)
                    spearman_ci = tuple(np.tanh(z_ci))
                except Exception as e:
                    logger.debug(f"Could not compute Spearman CI: {e}")
                    spearman_ci = (0.0, 0.0)
            else:
                spearman_ci = (0.0, 0.0)

            # Add note about index-based calculations
            metadata["mae_rmse_note"] = "MAE/RMSE calculations use mapped indices (excluding 'nA' values), not original values"
            metadata["calculation_method"] = "Values mapped to indices for correlation calculation; 'nA' values excluded from correlation and error metrics"

            return {
                "agreement": float(agreement),
                "weighted_kappa": float(weighted_kappa) if weighted_kappa is not None else 0.0,
                "spearman": float(spearman) if spearman is not None else 0.0,
                "kendall": float(kendall) if kendall is not None else 0.0,
                "pearson": float(pearson) if pearson is not None else 0.0,
                "mae": float(mae),
                "rmse": float(rmse),
                "spearman_ci": (
                    spearman_ci if all(x is not None for x in spearman_ci) else (0.0, 0.0)
                ),
                "metadata": metadata,
            }

        except Exception as e:
            logger.warning(f"Error computing correlations: {e}")
            return {
                "agreement": 0.0,
                "weighted_kappa": 0.0,
                "spearman": 0.0,
                "kendall": 0.0,
                "pearson": 0.0,
                "mae": float("inf"),
                "rmse": float("inf"),
                "spearman_ci": (0.0, 0.0),
                "metadata": {
                    **metadata,
                    "error": f"Error computing correlations: {str(e)}",
                    "mae_rmse_note": "Errors occurred, values not calculated",
                },
            }

    def analyze(self, annotations: Annotations) -> CorrelationResult:
        """Analyze correlations between expert and non-expert annotations.

        Args:
            annotations: The annotations to analyze

        Returns:
            Dictionary containing correlation results for boolean and ordinal metrics
        """
        # Initialize data structures to collect values by metric
        metric_values: Dict[str, Dict[str, List[Any]]] = defaultdict(lambda: defaultdict(list))

        # Collect values by metric and technique
        for exercise in annotations.annotations.values():
            for metric_id, techniques in exercise.metrics.items():
                # Skip if expert annotation is missing
                if self.expert_id not in techniques:
                    continue

                expert_value = techniques[self.expert_id].score
                for technique_id, annotation in techniques.items():
                    if technique_id != self.expert_id:
                        # Store pairs of expert and non-expert values
                        metric_values[metric_id][technique_id].append(
                            (expert_value, annotation.score)
                        )

        # Compute correlations for each metric
        boolean_metrics: Dict[str, Dict[str, BooleanCorrelation]] = {}
        ordinal_metrics: Dict[str, Dict[str, OrdinalCorrelation]] = {}

        for metric_id, technique_pairs in metric_values.items():
            metric_type = METRIC_TYPE_MAPPING.get(metric_id)
            if not metric_type:
                continue

            if metric_type == bool:
                boolean_metrics[metric_id] = {}
                for technique_id, pairs in technique_pairs.items():
                    if not pairs:
                        continue
                    expert_values, other_values = zip(*pairs)
                    boolean_metrics[metric_id][technique_id] = self._compute_boolean_correlation(
                        list(cast(Tuple[bool, ...], expert_values)),
                        list(cast(Tuple[bool, ...], other_values)),
                        metric_id
                    )
            elif metric_type in (BloomLevel, DifficultyLevel, ExerciseRelevance):
                ordinal_metrics[metric_id] = {}
                for technique_id, pairs in technique_pairs.items():
                    if not pairs:
                        continue
                    expert_values, other_values = zip(*pairs)
                    ordinal_metrics[metric_id][technique_id] = self._compute_ordinal_correlation(
                        list(expert_values),
                        list(other_values),
                        metric_type,
                    )

        return {
            "boolean_metrics": boolean_metrics,
            "ordinal_metrics": ordinal_metrics,
        }
