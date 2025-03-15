import sys

sys.setrecursionlimit(10000)

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from data.exploratory_metrics import EXPLORATORY_METRICS
from src.schemas.metric_config_schema import MetricsConfig
from src.utils.paths import get_dataset_path, get_human_annotations_final_path, get_single_evals_dir

from .data_loader import load_data


def convert_value(val):
    """Convert boolean to 0/1, numeric strings to float, leave numbers as-is.
    'nA' values are converted to NaN as they represent 'not applicable'."""
    if isinstance(val, bool):
        return int(val)
    elif isinstance(val, (int, float)):
        return val
    elif isinstance(val, str):
        try:
            # Treat 'nA' as NaN (not applicable)
            if val.lower() == "na":
                return np.nan
            return float(val)
        except ValueError:
            print(f"Warning: Cannot convert string value '{val}' to float, using NaN.")
            return np.nan
    else:
        print(f"Warning: Unsupported type {type(val)} for value {val}.")
        return np.nan


def analyze_missing_data(df, problem_type):
    """Analyze and report missing data patterns."""
    missing_counts = df.isnull().sum()
    missing_pct = (missing_counts / len(df)) * 100

    print(f"\n{problem_type.capitalize()} - Missing data analysis:")
    for col in missing_counts[missing_counts > 0].index:
        print(f"  - {col}: {missing_counts[col]} ({missing_pct[col]:.1f}%)")

    return missing_counts, missing_pct


def check_class_balance(y, problem_type):
    """Check and report class balance in the target variable."""
    class_counts = y.value_counts()
    class_pct = (class_counts / len(y)) * 100

    print(f"\n{problem_type.capitalize()} - Target variable 'chosen' distribution:")
    for class_val, count in class_counts.items():
        label = "Chosen" if class_val == 1 else "Not Chosen"
        print(f"  - {label}: {count} ({class_pct[class_val]:.1f}%)")

    # Check for severe imbalance
    if min(class_pct) < 20:
        print(f"  WARNING: Severe class imbalance detected!")

    return class_counts, class_pct


def prepare_datasets(dataset, annotations, metrics_config):
    num_data = []  # For numerical problems
    radio_data = []  # For radio-button problems
    missing_keys_count = {}  # Track missing keys
    categorical_features = set()  # Track categorical features

    # Get metric sets from the schema
    numerical_keys = sorted(metrics_config.numerical_metrics)
    radio_button_keys = sorted(metrics_config.radio_metrics)

    # Identify categorical features from metrics config
    categorical_metrics = metrics_config.categorical_metrics

    for entry in dataset:
        # Get exercise ID and check if it's in annotations
        ex_uuid = str(entry.exercise_id)  # Convert UUID to string for comparison
        if ex_uuid not in annotations:
            print(f"Warning: No annotation found for exercise {ex_uuid}. Skipping.")
            continue

        # Get chosen answer
        chosen = entry.chosen
        if chosen is None:
            print(f"Warning: Exercise {ex_uuid} is missing 'chosen' field. Skipping.")
            continue

        # Get answer type from exercise
        answer_type = entry.exercise.answer_type
        if answer_type not in ["numerical", "radio_button"]:
            # Skip unknown types.
            print(
                f"Info: Exercise {ex_uuid} has unrecognized answer_type '{answer_type}'. Skipping."
            )
            continue

        ann = annotations[ex_uuid]
        if "metrics" not in ann:
            print(f"Warning: Annotation for exercise {ex_uuid} is missing 'metrics'. Skipping.")
            continue

        metrics = ann["metrics"]
        # Select relevant keys
        if answer_type == "numerical":
            keys = numerical_keys
        else:
            keys = radio_button_keys

        row = {}
        row["chosen"] = int(chosen)  # convert boolean to int (0 or 1)
        # Extract and convert the relevant metrics
        for key in keys:
            if key in metrics:
                row[key] = convert_value(metrics[key])
                # Track categorical features
                if key in categorical_metrics:
                    categorical_features.add(key)
            else:
                # Track missing key instead of printing immediately
                if key not in missing_keys_count:
                    missing_keys_count[key] = 0
                missing_keys_count[key] += 1
                row[key] = np.nan

        # Append row to the appropriate dataset
        if answer_type == "numerical":
            num_data.append(row)
        else:
            radio_data.append(row)

    # Print summary of missing keys
    if missing_keys_count:
        print("\nSummary of missing metrics:")
        for key, count in sorted(missing_keys_count.items()):
            print(f"  - {key}: missing in {count} exercises")

    print(f"\nPrepared {len(num_data)} numerical and {len(radio_data)} radio-button exercises.")
    print(
        f"Identified {len(categorical_features)} categorical features: {sorted(categorical_features)}"
    )

    df_num = pd.DataFrame(num_data)
    df_radio = pd.DataFrame(radio_data)
    return df_num, df_radio, categorical_features


def handle_missing_data(df, problem_type, missing_threshold=0.3):
    """Handle missing data with appropriate strategies."""
    if df.empty:
        return df, []

    # First, analyze missing data
    missing_counts, missing_pct = analyze_missing_data(df, problem_type)

    # Drop features with too much missing data
    high_missing_cols = missing_pct[missing_pct > missing_threshold * 100].index
    dropped_features = []
    if len(high_missing_cols) > 0:
        print(
            f"\nDropping {len(high_missing_cols)} features with >{missing_threshold*100:.0f}% missing data:"
        )
        print(f"  {list(high_missing_cols)}")
        dropped_features = list(high_missing_cols)
        df = df.drop(columns=high_missing_cols)

    # Drop rows with any missing values
    before = len(df)
    df = df.dropna()
    after = len(df)
    if after < before:
        print(f"\nDropped {before - after} rows with missing values.")

    return df, dropped_features


def train_random_forest(df, problem_type, random_state=42, test_size=0.2):
    """Train Random Forest with proper train/test split and evaluation."""
    # Check if dataframe is empty
    if df.empty:
        print(f"Warning: No data for {problem_type} problems. Skipping training.")
        return None, None, None, None, None

    # Handle missing data
    df, dropped_features = handle_missing_data(df, problem_type)

    if df.empty:
        print(f"Warning: No data left after handling missing values for {problem_type} problems.")
        return None, None, None, None, None

    # Separate features and target
    X = df.drop(columns=["chosen"])
    y = df["chosen"]

    # Check class balance
    check_class_balance(y, problem_type)

    # Split data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(
        f"\nTraining Random Forest on {len(X_train)} {problem_type} exercises "
        f"with {X.shape[1]} features. Test set: {len(X_test)} exercises."
    )

    # Initialize and train random forest with better hyperparameters
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,  # Limit depth to prevent overfitting
        min_samples_split=5,
        min_samples_leaf=2,
        oob_score=True,
        random_state=random_state,
        n_jobs=-1,  # Use all available cores
    )
    clf.fit(X_train, y_train)

    # Evaluate on training and test sets
    y_train_pred = clf.predict(X_train)
    y_test_pred = clf.predict(X_test)

    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    oob_score = clf.oob_score_ if hasattr(clf, "oob_score_") else None

    # Perform cross-validation with fixed random state
    kf = KFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(clf, X, y, cv=kf, scoring="accuracy")
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()

    print(f"\n{problem_type.capitalize()} model performance:")
    print(f"  Training Accuracy: {train_accuracy:.3f}")
    print(f"  Test Accuracy: {test_accuracy:.3f}")
    if oob_score is not None:
        print(f"  OOB Score: {oob_score:.3f}")
    print(f"  Cross-validation: {cv_mean:.3f} (+/- {cv_std:.3f})")

    # Print classification report for test set
    print(f"\nClassification Report ({problem_type}):")
    print(classification_report(y_test, y_test_pred, target_names=["Not Chosen", "Chosen"]))

    # Store evaluation metrics
    eval_metrics = {
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "oob_score": oob_score,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }

    return clf, X.columns.tolist(), eval_metrics, dropped_features


def get_metric_type_marker(metric_name):
    """Return a LaTeX-compatible marker for radio/numerical metrics."""
    metrics_config = MetricsConfig.load("metrics_002")
    metric = next((m for m in metrics_config.metrics if m.metric_id == metric_name), None)
    if metric is None:
        return ""

    if metric.radio_only and not metric.numerical_only:
        return r"$^{\text{radio}}$"
    elif metric.numerical_only and not metric.radio_only:
        return r"$^{\text{num}}$"
    return ""


def create_latex_table(features, importances, eval_metrics, problem_type, dropped_features=None):
    """Create LaTeX table with feature importances and model performance."""
    # Create a sorted list of features by importance (descending)
    feature_importance = list(zip(features, importances))
    feature_importance.sort(key=lambda x: x[1], reverse=True)

    # Start constructing the LaTeX table
    latex_str = "\\begin{table}[ht]\n\\centering\n"
    latex_str += "\\begin{tabular}{lr}\n\\hline\n"
    latex_str += "Feature & Importance \\\\\n\\hline\n"
    for feat, imp in feature_importance:
        # Add metric type marker
        feat_with_marker = feat + get_metric_type_marker(feat)
        # Check if metric is exploratory
        is_exploratory = feat in EXPLORATORY_METRICS
        if is_exploratory:
            latex_str += f"\\small{{\\textcolor{{gray}}{{{feat_with_marker}}}}} & \\small{{\\textcolor{{gray}}{{{imp:.3f}}}}} \\\\\n"
        else:
            latex_str += f"{feat_with_marker} & {imp:.3f} \\\\\n"
    latex_str += "\\hline\n\\end{tabular}\n"

    # Build comprehensive caption
    caption = f"Random Forest Feature Importances for \\textbf{{{problem_type}}} problems. "
    caption += f"Model trained with {eval_metrics['train_size']} training and {eval_metrics['test_size']} test samples, "
    caption += f"5-fold cross-validation. "
    caption += f"Test Accuracy: {eval_metrics['test_accuracy']:.3f}, "
    caption += f"CV Score: {eval_metrics['cv_mean']:.3f} (\\textpm {eval_metrics['cv_std']:.3f})"
    if eval_metrics["oob_score"] is not None:
        caption += f", OOB Score: {eval_metrics['oob_score']:.3f}"
    if dropped_features:
        caption += f". Dropped features with \\textgreater 30\\% missing values ('nA'): {', '.join(dropped_features)}"
    caption += ". Rows with missing values were dropped."
    caption += " Gray entries indicate exploratory metrics with less than 30 samples for at least one of their labels."

    # Use double curly braces for literal LaTeX braces
    latex_str += f"\\caption{{{caption}}}\n\\end{{table}}\n"
    return latex_str


def prepare_unified_dataset(dataset, annotations, metrics_config):
    """Prepare unified dataset with common features and problem type indicator."""
    # Get common features (mutual metrics) from the schema
    common_keys = sorted(metrics_config.mutual_metrics)
    unified_data = []
    missing_keys_count = {}  # Track missing keys
    categorical_features = set()  # Track categorical features

    # Identify categorical features from metrics config
    categorical_metrics = metrics_config.categorical_metrics

    for entry in dataset:
        # Get exercise ID and check if it's in annotations
        ex_uuid = str(entry.exercise_id)  # Convert UUID to string for comparison
        if ex_uuid not in annotations:
            print(f"Warning: No annotation found for exercise {ex_uuid}. Skipping.")
            continue

        # Get chosen answer
        chosen = entry.chosen
        if chosen is None:
            print(f"Warning: Exercise {ex_uuid} is missing 'chosen' field. Skipping.")
            continue

        # Get answer type from exercise
        answer_type = entry.exercise.answer_type
        if answer_type not in ["numerical", "radio_button"]:
            print(
                f"Info: Exercise {ex_uuid} has unrecognized answer_type '{answer_type}'. Skipping."
            )
            continue

        ann = annotations[ex_uuid]
        if "metrics" not in ann:
            print(f"Warning: Annotation for exercise {ex_uuid} is missing 'metrics'. Skipping.")
            continue

        metrics = ann["metrics"]
        row = {}
        row["chosen"] = int(chosen)
        # Extract only the common features
        for key in common_keys:
            if key in metrics:
                row[key] = convert_value(metrics[key])
                # Track categorical features
                if key in categorical_metrics:
                    categorical_features.add(key)
            else:
                # Track missing key instead of printing immediately
                if key not in missing_keys_count:
                    missing_keys_count[key] = 0
                missing_keys_count[key] += 1
                row[key] = np.nan
        row["problem-type-is-radio"] = 1.0 if answer_type == "radio_button" else 0.0
        unified_data.append(row)

    # Print summary of missing keys
    if missing_keys_count:
        print("\nSummary of missing metrics in unified dataset:")
        for key, count in sorted(missing_keys_count.items()):
            print(f"  - {key}: missing in {count} exercises")

    print(
        f"\nPrepared unified dataset with {len(unified_data)} exercises using {len(common_keys)} common features and problem_type indicator."
    )
    print(
        f"Identified {len(categorical_features)} categorical features in unified dataset: {sorted(categorical_features)}"
    )

    df = pd.DataFrame(unified_data)

    # Print distribution of problem-type-is-radio
    radio_count = df["problem-type-is-radio"].sum()
    numerical_count = len(df) - radio_count
    print(f"\nProblem type distribution in unified dataset:")
    print(f"  - Radio button problems: {int(radio_count)} ({radio_count/len(df)*100:.1f}%)")
    print(f"  - Numerical problems: {int(numerical_count)} ({numerical_count/len(df)*100:.1f}%)")

    return df, common_keys


def save_feature_importance_csv(clf, features, output_path, problem_type):
    """Save feature importances to CSV for further analysis."""
    feature_importance = list(zip(features, clf.feature_importances_))
    feature_importance.sort(key=lambda x: x[1], reverse=True)

    df_importance = pd.DataFrame(feature_importance, columns=["Feature", "Importance"])
    df_importance["Problem_Type"] = problem_type

    csv_path = output_path.parent / f"{output_path.stem}_importance.csv"
    df_importance.to_csv(csv_path, index=False)
    print(f"Feature importances saved to {csv_path}")


def main():
    # Define file paths
    dataset_file = get_dataset_path()
    annotation_file = get_human_annotations_final_path()
    output_numeric = get_single_evals_dir() / "random_numeric.tex"
    output_radio = get_single_evals_dir() / "random_radio.tex"
    output_unified = get_single_evals_dir() / "random_unified.tex"

    # Load metrics configuration
    metrics_config = MetricsConfig.load("metrics_002")

    # Load the data
    dataset, annotations = load_data(dataset_file, annotation_file)
    if dataset is None or annotations is None:
        print("Error loading data. Exiting.")
        return

    # Prepare datasets for numerical and radio-button problems
    df_num, df_radio, categorical_features = prepare_datasets(dataset, annotations, metrics_config)

    # Train random forest for numerical problems
    clf_num, features_num, metrics_num, dropped_num = train_random_forest(df_num, "numerical")[:4]
    if clf_num is not None:
        importances_num = clf_num.feature_importances_
        latex_numeric = create_latex_table(
            features_num, importances_num, metrics_num, "numerical", dropped_num
        )
        try:
            with open(output_numeric, "w", encoding="utf-8") as f:
                f.write(latex_numeric)
            print(f"\nLatex table for numerical problems written to {output_numeric}")
            save_feature_importance_csv(clf_num, features_num, output_numeric, "numerical")
        except Exception as e:
            print(f"Error writing {output_numeric}: {e}")

    # Train random forest for radio-button problems
    clf_radio, features_radio, metrics_radio, dropped_radio = train_random_forest(
        df_radio, "radio-button"
    )[:4]
    if clf_radio is not None:
        importances_radio = clf_radio.feature_importances_
        latex_radio = create_latex_table(
            features_radio, importances_radio, metrics_radio, "radio-button", dropped_radio
        )
        try:
            with open(output_radio, "w", encoding="utf-8") as f:
                f.write(latex_radio)
            print(f"\nLatex table for radio-button problems written to {output_radio}")
            save_feature_importance_csv(clf_radio, features_radio, output_radio, "radio-button")
        except Exception as e:
            print(f"Error writing {output_radio}: {e}")

    # Prepare and train unified dataset
    df_unified, common_keys = prepare_unified_dataset(dataset, annotations, metrics_config)

    # Print problem type distribution for unified dataset
    radio_count = df_unified["problem-type-is-radio"].sum()
    numerical_count = len(df_unified) - radio_count
    print(f"\nProblem type distribution in unified dataset:")
    print(f"  - Radio button problems: {int(radio_count)} ({radio_count/len(df_unified)*100:.1f}%)")
    print(
        f"  - Numerical problems: {int(numerical_count)} ({numerical_count/len(df_unified)*100:.1f}%)"
    )

    clf_unified, features_unified, metrics_unified, dropped_unified = train_random_forest(
        df_unified, "unified"
    )[:4]
    if clf_unified is not None:
        importances_unified = clf_unified.feature_importances_
        latex_unified = create_latex_table(
            features_unified, importances_unified, metrics_unified, "unified", dropped_unified
        )
        try:
            with open(output_unified, "w", encoding="utf-8") as f:
                f.write(latex_unified)
            print(f"\nLatex table for unified problems written to {output_unified}")
            save_feature_importance_csv(clf_unified, features_unified, output_unified, "unified")
        except Exception as e:
            print(f"Error writing {output_unified}: {e}")

    print("\n=== Random Forest Analysis Complete ===")


if __name__ == "__main__":
    main()
