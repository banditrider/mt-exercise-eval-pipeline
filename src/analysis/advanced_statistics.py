"""Advanced statistical analysis for annotations."""

import warnings
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple, TypedDict, Union, cast

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2_contingency, mannwhitneyu, wilcoxon
from statsmodels.stats.proportion import proportion_confint

from src.analysis.base import AnalysisStep
from src.config import config
from src.schemas.automated_annotations_schema import Annotations
from src.schemas.metrics_schema import (
    METRIC_TYPE_MAPPING,
    BloomLevel,
    DifficultyLevel,
    ExerciseRelevance,
    MetricEnum,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def safe_proportion_confint(
    count: int, nobs: int, alpha: float = 0.05, method: str = "wilson"
) -> Tuple[float, float]:
    """Safely compute proportion confidence interval, handling edge cases.

    Args:
        count: Number of successes
        nobs: Number of trials
        alpha: Significance level
        method: Method to use for confidence interval

    Returns:
        Tuple of (lower, upper) confidence bounds
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # Convert warnings to exceptions
            return proportion_confint(count, nobs, alpha=alpha, method=method)
    except (RuntimeWarning, ValueError, ZeroDivisionError):
        # Handle edge cases
        if nobs == 0:
            return (0.0, 0.0)
        if count == 0:
            return (0.0, 1.0)
        if count == nobs:
            return (0.0, 1.0)
        # If we get here, there was some other numerical issue
        return (0.0, 1.0)


def compute_difference_array(arr1: np.ndarray, arr2: np.ndarray) -> np.ndarray:
    """Compute difference between arrays, handling boolean case.

    Args:
        arr1: First array
        arr2: Second array

    Returns:
        Difference array
    """
    if arr1.dtype == bool or arr2.dtype == bool:
        # For boolean arrays, use XOR for differences
        return np.logical_xor(arr1, arr2).astype(np.int64)
    return arr1.astype(np.float64) - arr2.astype(np.float64)


def compute_cohens_d(group1: np.ndarray, group2: np.ndarray) -> Tuple[float, Dict[str, str]]:
    """Compute Cohen's d effect size.

    Args:
        group1: First group's values
        group2: Second group's values

    Returns:
        Tuple of (effect size, metadata)
    """
    metadata = {}

    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        metadata["warning"] = "Insufficient sample size for Cohen's d"
        return 0.0, metadata

    # Convert arrays to float64 explicitly
    if group1.dtype == bool:
        group1 = group1.astype(np.int64)
        metadata["note"] = "Converted boolean values to integers"
    if group2.dtype == bool:
        group2 = group2.astype(np.int64)
        metadata["note"] = "Converted boolean values to integers"

    group1 = group1.astype(np.float64)
    group2 = group2.astype(np.float64)

    # Compute means
    mean1, mean2 = np.mean(group1), np.mean(group2)

    # Compute pooled standard deviation
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_se = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    # Compute Cohen's d
    if pooled_se == 0:
        metadata["warning"] = "Zero pooled standard deviation"
        return 0.0, metadata

    d = (mean2 - mean1) / pooled_se
    metadata["sample_sizes"] = f"n1={n1}, n2={n2}"
    return float(d), metadata


def convert_to_numeric(arr: np.ndarray) -> np.ndarray:
    """Convert array to numeric type, handling boolean and enum cases.

    Args:
        arr: Array to convert

    Returns:
        Numeric array
    """
    if arr.dtype == bool:
        return arr.astype(np.int64)
    return arr.astype(np.float64)


def ensure_json_serializable(obj: Any) -> Any:
    """Ensure object is JSON serializable.

    Args:
        obj: Object to convert

    Returns:
        JSON serializable object
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: ensure_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [ensure_json_serializable(x) for x in obj]
    if isinstance(
        obj,
        (
            np.int_,
            np.intc,
            np.intp,
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
        ),
    ):
        return int(obj)
    if isinstance(obj, (np.float16, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.bool_)):
        return bool(obj)
    return obj


class StatTestResult(TypedDict):
    """Results of statistical tests."""

    statistic: float
    p_value: float
    effect_size: float
    ci_lower: float
    ci_upper: float
    test_name: str
    interpretation: str


class DensityEstimation(TypedDict):
    """Density estimation results."""

    x: List[float]
    y: List[float]


class AdvancedStats(TypedDict):
    """Advanced statistical measures."""

    # Effect sizes
    cohens_d: float
    hedges_g: float
    glass_delta: Optional[float]

    # Statistical tests
    wilcoxon_test: StatTestResult
    mannwhitney_test: StatTestResult
    chi_square_test: StatTestResult

    # Confidence intervals
    bootstrap_ci: Dict[str, Tuple[float, float]]  # For various metrics

    # Distribution metrics
    skewness: float
    kurtosis: float
    normality_test: Dict[str, float]  # Shapiro-Wilk test results

    # Visualization-friendly summaries
    quartiles: Dict[str, float]
    percentiles: Dict[str, float]
    density_estimation: DensityEstimation

    metadata: Dict[str, str]


class AdvancedStatsResult(TypedDict):
    """Results of advanced statistical analysis."""

    boolean_metrics: Dict[str, Dict[str, AdvancedStats]]
    ordinal_metrics: Dict[str, Dict[str, AdvancedStats]]


class AdvancedStatisticsAnalysis(AnalysisStep[AdvancedStatsResult]):
    """Compute advanced statistical measures between expert and non-expert annotations."""

    def __init__(self):
        """Initialize the advanced statistics analysis."""
        self.expert_id = config.evaluation.analysis.steps.correlation.expert_technique_id
        self.n_bootstrap = 1000  # Number of bootstrap samples for CIs

    def _compute_effect_sizes(
        self, expert_values: np.ndarray, other_values: np.ndarray
    ) -> Tuple[Dict[str, float], Dict[str, str]]:
        """Compute various effect size measures.

        Args:
            expert_values: Expert's values
            other_values: Other annotator's values

        Returns:
            Tuple of (effect sizes dict, metadata dict)
        """
        metadata = {}
        try:
            # Convert to numeric if needed
            expert_arr = convert_to_numeric(expert_values)
            other_arr = convert_to_numeric(other_values)

            # Cohen's d
            d, d_metadata = compute_cohens_d(expert_arr, other_arr)
            metadata.update(d_metadata)

            # Hedges' g (bias-corrected d)
            n1, n2 = len(expert_arr), len(other_arr)
            if n1 >= 2 and n2 >= 2:
                g = d * (1 - (3 / (4 * (n1 + n2) - 9)))
            else:
                g = 0.0
                metadata["warning_hedges"] = "Insufficient sample size for Hedges' g"

            # Glass's Δ (using expert group as control)
            try:
                expert_std = np.std(expert_arr, ddof=1)
                if expert_std > 0:
                    delta = (np.mean(other_arr) - np.mean(expert_arr)) / expert_std
                else:
                    delta = None
                    metadata["warning_glass"] = "Zero standard deviation in expert group"
            except Exception as e:
                delta = None
                metadata["error_glass"] = str(e)

            return {
                "cohens_d": float(d),
                "hedges_g": float(g),
                "glass_delta": float(delta) if delta is not None else None,
            }, metadata

        except Exception as e:
            return {"cohens_d": 0.0, "hedges_g": 0.0, "glass_delta": None}, {"error": str(e)}

    def _compute_bootstrap_ci(
        self, values: np.ndarray, metric_func: Callable[[np.ndarray], float], alpha: float = 0.05
    ) -> Tuple[float, float]:
        """Compute bootstrap confidence intervals.

        Args:
            values: Values to bootstrap
            metric_func: Function to compute the metric
            alpha: Significance level

        Returns:
            Tuple of (lower, upper) confidence bounds
        """
        values = convert_to_numeric(values)  # Convert to numeric if needed
        n_samples = len(values)
        bootstrap_metrics: List[float] = []

        for _ in range(self.n_bootstrap):
            indices = np.random.randint(0, n_samples, size=n_samples)
            bootstrap_sample = values[indices]
            bootstrap_metrics.append(float(metric_func(bootstrap_sample)))

        ci = np.percentile(bootstrap_metrics, [alpha * 100, (1 - alpha) * 100])
        return (float(ci[0]), float(ci[1]))

    def _compute_visualization_metrics(
        self, values: np.ndarray
    ) -> Dict[str, Union[Dict[str, float], DensityEstimation]]:
        """Compute metrics useful for visualization.

        Args:
            values: Values to analyze

        Returns:
            Dictionary of visualization-friendly metrics
        """
        values = convert_to_numeric(values)  # Convert to numeric if needed

        quartiles = {
            "q1": float(np.percentile(values, 25)),
            "q2": float(np.percentile(values, 50)),
            "q3": float(np.percentile(values, 75)),
            "iqr": float(np.percentile(values, 75) - np.percentile(values, 25)),
        }

        percentiles = {
            f"p{p}": float(np.percentile(values, p)) for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]
        }

        # Simple density estimation for visualization
        try:
            density = stats.gaussian_kde(values)
            x_range = np.linspace(min(values), max(values), 100)
            density_values = [float(x) for x in density(x_range)]
            x_range_list = [float(x) for x in x_range]
        except Exception as e:
            logger.debug(f"Could not compute density estimation: {e}")
            density_values = []
            x_range_list = []

        return {
            "quartiles": quartiles,
            "percentiles": percentiles,
            "density_estimation": {"x": x_range_list, "y": density_values},
        }

    def _compute_statistical_tests(
        self, expert_arr: np.ndarray, other_arr: np.ndarray, is_binary: bool
    ) -> Tuple[Dict[str, StatTestResult], Dict[str, str]]:
        """Compute statistical tests with proper warning handling.

        Args:
            expert_arr: Expert's values
            other_arr: Other annotator's values
            is_binary: Whether the data is binary

        Returns:
            Tuple of (test results dict, metadata dict)
        """
        metadata: Dict[str, str] = {}

        # Ensure arrays are float64
        expert_arr = expert_arr.astype(np.float64)
        other_arr = other_arr.astype(np.float64)

        # Create default test result
        def create_default_test(name: str) -> StatTestResult:
            return StatTestResult(
                statistic=0.0,
                p_value=1.0,
                effect_size=0.0,
                ci_lower=0.0,
                ci_upper=0.0,
                test_name=name,
                interpretation="Could not compute",
            )

        # Initialize test results
        wilcoxon_result = create_default_test("wilcoxon")
        mannwhitney_result = create_default_test("mannwhitney")
        chi_square_result = create_default_test("chi_square")

        # Wilcoxon test
        try:
            with warnings.catch_warnings(record=True) as w:
                w_stat, w_pval = wilcoxon(expert_arr, other_arr)
                if len(w) > 0:
                    metadata["wilcoxon_warning"] = str(w[-1].message)

            w_effect = w_stat / (len(expert_arr) * (len(expert_arr) + 1) / 4)
            w_ci = safe_proportion_confint(int(w_stat), len(expert_arr))
            wilcoxon_result = StatTestResult(
                statistic=float(w_stat),
                p_value=float(w_pval),
                effect_size=float(w_effect),
                ci_lower=float(w_ci[0]),
                ci_upper=float(w_ci[1]),
                test_name="wilcoxon",
                interpretation=(
                    "Significant difference" if w_pval < 0.05 else "No significant difference"
                ),
            )
        except Exception as e:
            metadata["wilcoxon_error"] = str(e)

        # Mann-Whitney U test
        try:
            with warnings.catch_warnings(record=True) as w:
                mw_stat, mw_pval = mannwhitneyu(expert_arr, other_arr)
                if len(w) > 0:
                    metadata["mannwhitney_warning"] = str(w[-1].message)

            mw_effect = mw_stat / (len(expert_arr) * len(other_arr))
            mw_ci = safe_proportion_confint(int(mw_stat), len(expert_arr) * len(other_arr))
            mannwhitney_result = StatTestResult(
                statistic=float(mw_stat),
                p_value=float(mw_pval),
                effect_size=float(mw_effect),
                ci_lower=float(mw_ci[0]),
                ci_upper=float(mw_ci[1]),
                test_name="mannwhitney",
                interpretation=(
                    "Significant difference" if mw_pval < 0.05 else "No significant difference"
                ),
            )
        except Exception as e:
            metadata["mannwhitney_error"] = str(e)

        # Chi-square test
        try:
            with warnings.catch_warnings(record=True) as w:
                contingency = pd.crosstab(expert_arr, other_arr)
                chi2_stat, chi2_pval, dof, expected = chi2_contingency(contingency)
                if len(w) > 0:
                    metadata["chi_square_warning"] = str(w[-1].message)

            chi2_effect = np.sqrt(chi2_stat / (len(expert_arr) * min(contingency.shape)))
            chi2_ci = safe_proportion_confint(int(chi2_stat), len(expert_arr))

            # Check for single class case
            if contingency.shape[0] == 1 or contingency.shape[1] == 1:
                metadata["chi_square_note"] = "Single class case detected"
                chi2_effect = 1.0 if np.all(expert_arr == other_arr) else 0.0

            chi_square_result = StatTestResult(
                statistic=float(chi2_stat),
                p_value=float(chi2_pval),
                effect_size=float(chi2_effect),
                ci_lower=float(chi2_ci[0]),
                ci_upper=float(chi2_ci[1]),
                test_name="chi_square",
                interpretation=(
                    "Significant association" if chi2_pval < 0.05 else "No significant association"
                ),
            )
        except Exception as e:
            metadata["chi_square_error"] = str(e)

        return {
            "wilcoxon": wilcoxon_result,
            "mannwhitney": mannwhitney_result,
            "chi_square": chi_square_result,
        }, metadata

    def _compute_advanced_stats(
        self, expert_values: List[Any], other_values: List[Any], is_binary: bool = False
    ) -> AdvancedStats:
        """Compute advanced statistical measures.

        Args:
            expert_values: Expert's values
            other_values: Other annotator's values
            is_binary: Whether the data is binary

        Returns:
            Dictionary of advanced statistical measures
        """
        if not expert_values or not other_values:
            return {
                "cohens_d": 0.0,
                "hedges_g": 0.0,
                "glass_delta": None,
                "wilcoxon_test": {
                    "statistic": 0.0,
                    "p_value": 1.0,
                    "effect_size": 0.0,
                    "ci_lower": 0.0,
                    "ci_upper": 0.0,
                    "test_name": "wilcoxon",
                    "interpretation": "No data available",
                },
                "mannwhitney_test": {
                    "statistic": 0.0,
                    "p_value": 1.0,
                    "effect_size": 0.0,
                    "ci_lower": 0.0,
                    "ci_upper": 0.0,
                    "test_name": "mannwhitney",
                    "interpretation": "No data available",
                },
                "chi_square_test": {
                    "statistic": 0.0,
                    "p_value": 1.0,
                    "effect_size": 0.0,
                    "ci_lower": 0.0,
                    "ci_upper": 0.0,
                    "test_name": "chi_square",
                    "interpretation": "No data available",
                },
                "bootstrap_ci": {},
                "skewness": 0.0,
                "kurtosis": 0.0,
                "normality_test": {"statistic": 0.0, "p_value": 1.0},
                "quartiles": {},
                "percentiles": {},
                "density_estimation": {"x": [], "y": []},
                "metadata": {"warning": "No data available for analysis"},
            }

        try:
            metadata = {}

            # Convert to numpy arrays and ensure numeric
            expert_arr = convert_to_numeric(np.array(expert_values))
            other_arr = convert_to_numeric(np.array(other_values))

            # Effect sizes
            effect_sizes, effect_metadata = self._compute_effect_sizes(expert_arr, other_arr)
            metadata.update(effect_metadata)

            # Statistical tests
            test_results, test_metadata = self._compute_statistical_tests(
                expert_arr, other_arr, is_binary
            )
            metadata.update(test_metadata)

            # Bootstrap confidence intervals
            bootstrap_ci = {}
            try:
                with warnings.catch_warnings(record=True) as w:
                    diff_arr = compute_difference_array(other_arr, expert_arr)
                    bootstrap_ci["mean_difference"] = self._compute_bootstrap_ci(diff_arr, np.mean)
                    bootstrap_ci["median_difference"] = self._compute_bootstrap_ci(
                        diff_arr, np.median
                    )
                    if len(w) > 0:
                        metadata["bootstrap_warning"] = str(w[-1].message)
            except Exception as e:
                metadata["bootstrap_error"] = str(e)

            # Distribution metrics
            try:
                with warnings.catch_warnings(record=True) as w:
                    diff_arr = compute_difference_array(other_arr, expert_arr)
                    skewness = float(stats.skew(diff_arr))
                    kurtosis = float(stats.kurtosis(diff_arr))

                    if len(diff_arr) >= 3:
                        shapiro_stat, shapiro_p = stats.shapiro(diff_arr)
                        normality_test = {
                            "statistic": float(shapiro_stat),
                            "p_value": float(shapiro_p),
                        }
                    else:
                        normality_test = {"statistic": 0.0, "p_value": 1.0}
                        metadata["normality_warning"] = "Insufficient samples for normality test"

                    if len(w) > 0:
                        metadata["distribution_warning"] = str(w[-1].message)
            except Exception as e:
                metadata["distribution_error"] = str(e)
                skewness = 0.0
                kurtosis = 0.0
                normality_test = {"statistic": 0.0, "p_value": 1.0}

            # Visualization metrics
            try:
                with warnings.catch_warnings(record=True) as w:
                    diff_arr = compute_difference_array(other_arr, expert_arr)
                    viz_metrics = self._compute_visualization_metrics(diff_arr)
                    if len(w) > 0:
                        metadata["visualization_warning"] = str(w[-1].message)
            except Exception as e:
                metadata["visualization_error"] = str(e)
                viz_metrics = {
                    "quartiles": {},
                    "percentiles": {},
                    "density_estimation": {"x": [], "y": []},
                }

            result = {
                **effect_sizes,
                "wilcoxon_test": test_results["wilcoxon"],
                "mannwhitney_test": test_results["mannwhitney"],
                "chi_square_test": test_results["chi_square"],
                "bootstrap_ci": bootstrap_ci,
                "skewness": skewness,
                "kurtosis": kurtosis,
                "normality_test": normality_test,
                **viz_metrics,
                "metadata": {
                    "total_samples": str(len(expert_values)),
                    "data_type": "binary" if is_binary else "ordinal",
                    **metadata,
                },
            }

            return ensure_json_serializable(result)

        except Exception as e:
            logger.warning(f"Error computing advanced statistics: {e}")
            return {
                "cohens_d": 0.0,
                "hedges_g": 0.0,
                "glass_delta": None,
                "wilcoxon_test": {
                    "statistic": 0.0,
                    "p_value": 1.0,
                    "effect_size": 0.0,
                    "ci_lower": 0.0,
                    "ci_upper": 0.0,
                    "test_name": "wilcoxon",
                    "interpretation": "Error in computation",
                },
                "mannwhitney_test": {
                    "statistic": 0.0,
                    "p_value": 1.0,
                    "effect_size": 0.0,
                    "ci_lower": 0.0,
                    "ci_upper": 0.0,
                    "test_name": "mannwhitney",
                    "interpretation": "Error in computation",
                },
                "chi_square_test": {
                    "statistic": 0.0,
                    "p_value": 1.0,
                    "effect_size": 0.0,
                    "ci_lower": 0.0,
                    "ci_upper": 0.0,
                    "test_name": "chi_square",
                    "interpretation": "Error in computation",
                },
                "bootstrap_ci": {},
                "skewness": 0.0,
                "kurtosis": 0.0,
                "normality_test": {"statistic": 0.0, "p_value": 1.0},
                "quartiles": {},
                "percentiles": {},
                "density_estimation": {"x": [], "y": []},
                "metadata": {"total_samples": str(len(expert_values)), "error": str(e)},
            }

    def analyze(self, annotations: Annotations) -> AdvancedStatsResult:
        """Analyze advanced statistics between expert and non-expert annotations.

        Args:
            annotations: The annotations to analyze

        Returns:
            Dictionary containing advanced statistics for boolean and ordinal metrics
        """
        # Initialize data structures to collect pairs of expert and non-expert values
        metric_values: Dict[str, Dict[str, List[Tuple[Any, Any]]]] = defaultdict(
            lambda: defaultdict(list)
        )

        # Collect pairs of expert and non-expert values by metric and technique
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

        # Compute advanced statistics for each metric
        boolean_metrics: Dict[str, Dict[str, AdvancedStats]] = {}
        ordinal_metrics: Dict[str, Dict[str, AdvancedStats]] = {}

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
                    boolean_metrics[metric_id][technique_id] = self._compute_advanced_stats(
                        list(expert_values), list(other_values), is_binary=True
                    )
            elif metric_type in (BloomLevel, DifficultyLevel, ExerciseRelevance):
                # This is where we handle ordinal metrics
                ordinal_metrics[metric_id] = {}

                # Get all valid values for this metric type
                valid_numeric_values = set()
                if hasattr(metric_type, "get_valid_annotation_values"):
                    try:
                        valid_numeric_values = {
                            val
                            for val in metric_type.get_valid_annotation_values()
                            if val.isdigit()
                        }
                        logger.debug(
                            f"Valid numeric annotation values for {metric_id}: {valid_numeric_values}"
                        )
                    except (ValueError, AttributeError) as e:
                        logger.debug(f"Could not get valid annotation values for {metric_id}: {e}")

                # Log warning if no valid numeric values were found
                if not valid_numeric_values:
                    logger.warning(
                        f"No valid numeric values found for metric type {metric_type.__name__} with ID {metric_id}"
                    )
                else:
                    logger.debug(
                        f"Found {len(valid_numeric_values)} valid numeric values for {metric_type.__name__}: {valid_numeric_values}"
                    )

                for technique_id, pairs in technique_pairs.items():
                    if not pairs:
                        continue
                    expert_values, other_values = zip(*pairs)

                    # Convert enum values to their numeric representation
                    expert_nums = []
                    for v in expert_values:
                        # Handle both direct string values and objects with a value attribute
                        if hasattr(v, "value"):
                            value = v.value
                        else:
                            value = str(v)  # Convert to string if it's a direct value

                        if value in valid_numeric_values:
                            expert_nums.append(int(value))
                        else:
                            expert_nums.append(None)
                            logger.debug(
                                f"  - Expert value filtered: {value} (not in {valid_numeric_values})"
                            )

                    other_nums = []
                    for v in other_values:
                        # Handle both direct string values and objects with a value attribute
                        if hasattr(v, "value"):
                            value = v.value
                        else:
                            value = str(v)  # Convert to string if it's a direct value

                        if value in valid_numeric_values:
                            other_nums.append(int(value))
                        else:
                            other_nums.append(None)
                            logger.debug(
                                f"  - Other value filtered: {value} (not in {valid_numeric_values})"
                            )

                    # Filter out None values before passing to _compute_advanced_stats
                    valid_pairs = [
                        (e, o)
                        for e, o in zip(expert_nums, other_nums)
                        if e is not None and o is not None
                    ]
                    if not valid_pairs:
                        logger.warning(
                            f"No valid pairs remained after filtering for metric {metric_id} and technique {technique_id}"
                        )
                        continue

                    expert_filtered, other_filtered = zip(*valid_pairs)

                    # Create the advanced stats
                    ordinal_metrics[metric_id][technique_id] = self._compute_advanced_stats(
                        list(expert_filtered), list(other_filtered), is_binary=False
                    )

                    # Store valid values information in metadata
                    if (
                        valid_numeric_values
                        and "metadata" in ordinal_metrics[metric_id][technique_id]
                    ):
                        ordinal_metrics[metric_id][technique_id]["metadata"][
                            "valid_annotation_values"
                        ] = str(sorted(valid_numeric_values))

        return {"boolean_metrics": boolean_metrics, "ordinal_metrics": ordinal_metrics}
