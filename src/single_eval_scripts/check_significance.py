import os
import pandas as pd
from src.utils.paths import get_single_evals_dir


def analyze_significance_tables():
    # Get the directory containing the significance tables
    base_dir = get_single_evals_dir()

    # Define paths to significance tables
    sig_05_path = base_dir / "feature-feature-spearman-correlations_significant.csv"
    sig_01_path = base_dir / "feature-feature-spearman-correlations_very_significant.csv"
    sig_001_path = base_dir / "feature-feature-spearman-correlations_highly_significant.csv"

    # Load the tables
    sig_05 = pd.read_csv(sig_05_path, index_col=0)
    sig_01 = pd.read_csv(sig_01_path, index_col=0)
    sig_001 = pd.read_csv(sig_001_path, index_col=0)

    # Function to get significant pairs from a table
    def get_significant_pairs(df):
        pairs = []
        for i, var1 in enumerate(df.index):
            for j, var2 in enumerate(df.columns):
                if j <= i:  # Skip diagonal and lower triangle
                    continue
                val = df.loc[var1, var2]
                if pd.notna(val) and val != "":
                    pairs.append((var1, var2, float(val)))
        return pairs

    # Get pairs for each significance level
    pairs_05 = set((var1, var2) for var1, var2, _ in get_significant_pairs(sig_05))
    pairs_01 = set((var1, var2) for var1, var2, _ in get_significant_pairs(sig_01))
    pairs_001 = set((var1, var2) for var1, var2, _ in get_significant_pairs(sig_001))

    # Categorize pairs by their highest significance level
    highest_05 = pairs_05 - pairs_01 - pairs_001  # Only in 0.05
    highest_01 = pairs_01 - pairs_001  # In 0.01 but not in 0.001
    highest_001 = pairs_001  # In 0.001

    # Get correlation values for each pair
    def get_correlation_value(var1, var2):
        try:
            return float(sig_05.loc[var1, var2])
        except:
            return 0.0

    # Print summary
    print("\n=== Significance Level Summary ===")
    print(f"Highest level p < 0.05 (orange border): {len(highest_05)} pairs")
    print(f"Highest level p < 0.01 (brown border): {len(highest_01)} pairs")
    print(f"Highest level p < 0.001 (purple border): {len(highest_001)} pairs")

    # Print pairs for each highest level
    print("\n=== Pairs with highest significance p < 0.05 (orange border) ===")
    for var1, var2 in sorted(highest_05):
        val = get_correlation_value(var1, var2)
        print(f"{var1} - {var2}: {val:.3f}")

    print("\n=== Pairs with highest significance p < 0.01 (brown border) ===")
    for var1, var2 in sorted(highest_01):
        val = get_correlation_value(var1, var2)
        print(f"{var1} - {var2}: {val:.3f}")

    print("\n=== Pairs with highest significance p < 0.001 (purple border) ===")
    for var1, var2 in sorted(highest_001):
        val = get_correlation_value(var1, var2)
        print(f"{var1} - {var2}: {val:.3f}")


if __name__ == "__main__":
    analyze_significance_tables()
