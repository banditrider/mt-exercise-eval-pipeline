import os
import traceback

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

# Flag to control whether to show significance borders on edges
SHOW_SIGNIFICANCE_BORDERS = False


def create_correlation_graph(csv_path, output_path, threshold=0.3):
    """
    Create a correlation graph from a correlation matrix CSV file.

    Args:
        csv_path (str): Path to the correlation matrix CSV file
        output_path (str): Path to save the output graph
        threshold (float): Minimum absolute correlation value to include in the graph
    """
    try:
        print(f"Loading correlation matrix from: {csv_path}")

        # Check if file exists
        if not os.path.exists(csv_path):
            print(f"Error: File not found: {csv_path}")
            return

        # Load correlation matrix
        df = pd.read_csv(csv_path, index_col=0)
        print(f"Loaded correlation matrix with shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")

        # Load significance matrices
        base_dir = os.path.dirname(csv_path)
        sig_05_path = os.path.join(
            base_dir, "feature-feature-spearman-correlations_significant.csv"
        )
        sig_01_path = os.path.join(
            base_dir, "feature-feature-spearman-correlations_very_significant.csv"
        )
        sig_001_path = os.path.join(
            base_dir, "feature-feature-spearman-correlations_highly_significant.csv"
        )

        # Load significance data if available and borders are enabled
        sig_05 = None
        sig_01 = None
        sig_001 = None

        if SHOW_SIGNIFICANCE_BORDERS:
            if os.path.exists(sig_05_path):
                sig_05 = pd.read_csv(sig_05_path, index_col=0)
                print("Loaded significance data (p < 0.05)")
            if os.path.exists(sig_01_path):
                sig_01 = pd.read_csv(sig_01_path, index_col=0)
                print("Loaded significance data (p < 0.01)")
            if os.path.exists(sig_001_path):
                sig_001 = pd.read_csv(sig_001_path, index_col=0)
                print("Loaded significance data (p < 0.001)")

        # Convert to numeric, replacing non-numeric values with NaN
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Build graph
        G = nx.Graph()

        # Track nodes with any valid correlations
        nodes_with_edges = set()

        # Find max absolute correlation for scaling
        max_abs_corr = 0
        valid_correlations = []

        # First pass: find all valid correlations and max value
        for i, var1 in enumerate(df.columns):
            for j, var2 in enumerate(df.columns):
                if j <= i:
                    continue
                rho = df.loc[var1, var2]
                if pd.notna(rho) and abs(rho) >= threshold:
                    # Determine significance level
                    sig_level = 0
                    if SHOW_SIGNIFICANCE_BORDERS:
                        # Check each significance level independently
                        is_sig_001 = False
                        is_sig_01 = False
                        is_sig_05 = False

                        if (
                            sig_001 is not None
                            and var1 in sig_001.index
                            and var2 in sig_001.columns
                        ):
                            val = sig_001.loc[var1, var2]
                            is_sig_001 = pd.notna(val) and val != ""

                        if sig_01 is not None and var1 in sig_01.index and var2 in sig_01.columns:
                            val = sig_01.loc[var1, var2]
                            is_sig_01 = pd.notna(val) and val != ""

                        if sig_05 is not None and var1 in sig_05.index and var2 in sig_05.columns:
                            val = sig_05.loc[var1, var2]
                            is_sig_05 = pd.notna(val) and val != ""

                        # Set highest significance level
                        if is_sig_001:
                            sig_level = 3
                        elif is_sig_01:
                            sig_level = 2
                        elif is_sig_05:
                            sig_level = 1

                    valid_correlations.append((var1, var2, rho, sig_level))
                    max_abs_corr = max(max_abs_corr, abs(rho))
                    nodes_with_edges.add(var1)
                    nodes_with_edges.add(var2)

        print(f"\nMax absolute correlation: {max_abs_corr:.3f}")

        # Second pass: add edges
        edge_count = 0
        sig_counts = {0: 0, 1: 0, 2: 0, 3: 0}  # Track significance levels
        for var1, var2, rho, sig_level in valid_correlations:
            G.add_edge(var1, var2, weight=abs(rho), corr=rho, sig_level=sig_level)
            edge_count += 1
            sig_counts[sig_level] += 1

        print(f"Added {edge_count} edges with |correlation| >= {threshold}")

        # Print significance level breakdown
        if SHOW_SIGNIFICANCE_BORDERS:
            print("\nSignificance level breakdown:")
            print(f"  - No significance: {sig_counts[0]} edges")
            print(f"  - p < 0.05 (orange border): {sig_counts[1]} edges")
            print(f"  - p < 0.01 (brown border): {sig_counts[2]} edges")
            print(f"  - p < 0.001 (purple border): {sig_counts[3]} edges")

        # Identify all nodes that should be removed
        all_nodes = set(df.columns)
        removed_nodes = all_nodes - nodes_with_edges

        # Log removed nodes
        if removed_nodes:
            print(
                f"\nRemoved {len(removed_nodes)} isolated nodes (no correlations >= {threshold}):"
            )
            for node in sorted(removed_nodes):
                print(f"  - {node}")
        else:
            print("No isolated nodes removed.")

        if G.number_of_nodes() == 0:
            print(
                f"\nError: No nodes with correlations >= {threshold}. Try lowering the threshold."
            )
            return

        # Choose a layout with more spacing and use weights to group strongly correlated nodes
        print(f"\nGenerating layout for {G.number_of_nodes()} nodes...")
        # Use weight parameter to pull strongly correlated nodes together
        pos = nx.spring_layout(G, k=7, iterations=300, weight="weight", seed=140)

        # Create figure
        plt.figure(figsize=(8, 8))
        ax = plt.gca()

        # Define significance border colors
        sig_colors = {
            1: "#FF8C00",  # Orange for p < 0.05
            2: "#8B4513",  # Dark brown for p < 0.01
            3: "#6A0DAD",  # Purple for p < 0.001
        }

        # Draw edges with opacity based on correlation strength
        for u, v, attr in G.edges(data=True):
            rho = attr["corr"]
            sig_level = attr.get("sig_level", 0)

            # Set color based on positive/negative correlation
            color = "green" if rho > 0 else "red"
            # Set opacity based on absolute correlation value, scaled by max
            opacity = abs(rho) / max_abs_corr * 0.9  # Linear scaling from 0 to 0.9
            # Set width - increased 5x from previous (was abs(rho) * 4)
            width = abs(rho) * 20

            x_values = [pos[u][0], pos[v][0]]
            y_values = [pos[u][1], pos[v][1]]

            # Draw border if significant and borders are enabled
            if SHOW_SIGNIFICANCE_BORDERS and sig_level > 0:
                border_color = sig_colors[sig_level]
                border_width = width + 8  # Border is 4 units wider than the edge
                plt.plot(
                    x_values,
                    y_values,
                    color=border_color,
                    alpha=1.0,  # Full opacity for border
                    linewidth=border_width,
                    zorder=0,  # Draw border below the edge
                    solid_capstyle="round",
                )

            # Draw the actual edge
            plt.plot(
                x_values,
                y_values,
                color=color,
                alpha=opacity,
                linewidth=width,
                zorder=1,
                solid_capstyle="round",
            )

        # Draw nodes as rectangles with labels
        for node in G.nodes():
            x, y = pos[node]

            # Create temporary text to measure
            temp_text = ax.text(x, y, node, ha="center", va="center", fontsize=14, weight="normal")

            # Force draw to get accurate bounds
            plt.draw()

            # Get text bounds
            renderer = ax.figure.canvas.get_renderer()
            bbox = temp_text.get_window_extent(renderer=renderer)
            bbox_data = bbox.transformed(ax.transData.inverted())

            # Add more padding for width
            padding_x = 0.1  # Increased horizontal padding
            padding_y = 0.02
            width = 2.2 * bbox_data.width + padding_x
            height = bbox_data.height + padding_y

            # Remove the temporary text
            temp_text.remove()

            # Draw rectangle
            rect = FancyBboxPatch(
                (x - width / 2, y - height / 2),
                width,
                height,
                boxstyle="round,pad=0.01",
                facecolor="white",
                edgecolor="black",
                linewidth=1,
                zorder=2,
                alpha=0.8,  # Set background opacity
            )
            ax.add_patch(rect)

            # Add text on top of rectangle
            ax.text(x, y, node, ha="center", va="center", fontsize=12, weight="normal", zorder=3)

        # Set axis limits with padding
        x_coords = [pos[node][0] for node in G.nodes()]
        y_coords = [pos[node][1] for node in G.nodes()]

        # Calculate margins including text bounding boxes
        x_margin = (max(x_coords) - min(x_coords)) * 0.35  # Increased from 0.15 to 0.25
        y_margin = (max(y_coords) - min(y_coords)) * 0.1  # Increased from 0.15 to 0.25

        # Add extra padding for text bounding boxes
        for node in G.nodes():
            x, y = pos[node]
            # Create temporary text to measure
            temp_text = ax.text(x, y, node, ha="center", va="center", fontsize=14, weight="normal")
            # Force draw to get accurate bounds
            plt.draw()
            # Get text bounds
            renderer = ax.figure.canvas.get_renderer()
            bbox = temp_text.get_window_extent(renderer=renderer)
            bbox_data = bbox.transformed(ax.transData.inverted())
            # Remove the temporary text
            temp_text.remove()
            # Add half the width/height to margins
            x_margin = max(x_margin, bbox_data.width * 0.6)
            y_margin = max(y_margin, bbox_data.height * 0.6)

        ax.set_xlim(min(x_coords) - x_margin, max(x_coords) + x_margin)
        ax.set_ylim(min(y_coords) - y_margin, max(y_coords) + y_margin)

        ax.axis("off")
        plt.tight_layout()

        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Save in multiple formats
        base_path = os.path.splitext(output_path)[0]
        print(f"\nSaving graphs...")
        plt.savefig(f"{base_path}.pdf", format="pdf", dpi=300, bbox_inches="tight")
        plt.savefig(f"{base_path}.png", format="png", dpi=300, bbox_inches="tight")
        plt.close()

        print(f"\nSaved correlation graph to:")
        print(f"  - {base_path}.pdf")
        print(f"  - {base_path}.png")

        # Print summary statistics
        print(f"\nGraph statistics:")
        print(f"  - Total nodes: {G.number_of_nodes()}")
        print(f"  - Total edges: {G.number_of_edges()}")
        print(
            f"  - Positive correlations: {sum(1 for _, _, d in G.edges(data=True) if d['corr'] > 0)}"
        )
        print(
            f"  - Negative correlations: {sum(1 for _, _, d in G.edges(data=True) if d['corr'] < 0)}"
        )

    except Exception as e:
        print(f"Error occurred: {e}")
        traceback.print_exc()


def main():
    # Define paths
    csv_path = "output/single_evals/feature-feature-spearman-correlations.csv"
    output_path = "output/single_evals/feature-feature-correlation-graph.pdf"

    # Create graph with threshold of 0.3
    create_correlation_graph(csv_path, output_path, threshold=0.2)


if __name__ == "__main__":
    main()
