"""
Q2. Correlation Analysis and Pairwise Visualization
Using the California Housing dataset:
1. Loads the California Housing dataset.
2. Computes the correlation matrix for all numerical features.
3. Visualizes the correlation matrix using a heatmap.
4. Identifies features having strong positive and negative correlations.
5. Generates a pair plot for selected features.
6. Prints observations based on the correlation analysis.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import fetch_california_housing


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_strong_correlations(corr_matrix: pd.DataFrame, threshold: float = 0.4) -> tuple[list, list]:
    """Extract unique feature pairs with strong positive or negative correlation."""
    pos_pairs = []
    neg_pairs = []
    cols = corr_matrix.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr_matrix.iloc[i, j]
            if r >= threshold:
                pos_pairs.append((cols[i], cols[j], r))
            elif r <= -threshold:
                neg_pairs.append((cols[i], cols[j], r))
    pos_pairs.sort(key=lambda x: x[2], reverse=True)
    neg_pairs.sort(key=lambda x: x[2])
    return pos_pairs, neg_pairs


def plot_heatmap(corr_matrix: pd.DataFrame, save_path: Path) -> None:
    """Plot and save an annotated correlation heatmap."""
    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.85},
        ax=ax,
    )
    ax.set_title("Q2: Correlation Matrix Heatmap (California Housing)", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_pairplot(df: pd.DataFrame, selected_features: list[str], save_path: Path) -> None:
    """Plot and save a pair plot for selected features."""
    sns.set_theme(style="ticks")
    grid = sns.pairplot(
        df[selected_features],
        diag_kind="kde",
        plot_kws={"alpha": 0.25, "s": 10, "edgecolor": "none", "color": "#2b6cb0"},
        diag_kws={"color": "#2b6cb0", "fill": True},
        corner=False,
    )
    grid.fig.suptitle(
        "Q2: Pairwise Relationships of Selected California Housing Features",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    grid.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.show()
    plt.close(grid.fig)


def print_observations(corr_matrix: pd.DataFrame, pos_pairs: list, neg_pairs: list) -> None:
    """Print detailed observations derived from the correlation matrix."""
    target_corr = corr_matrix["MedHouseVal"].drop("MedHouseVal").sort_values(ascending=False)

    print("\n" + "=" * 75)
    print("OBSERVATIONS FROM CORRELATION ANALYSIS")
    print("=" * 75)
    print("1. Strongest Positive Correlations:")
    for f1, f2, r in pos_pairs:
        print(f"   - {f1} & {f2}: r = {r:+.4f}")

    print("\n2. Strongest Negative Correlations:")
    for f1, f2, r in neg_pairs:
        print(f"   - {f1} & {f2}: r = {r:+.4f}")

    print("\n3. Correlation with Target Variable (MedHouseVal):")
    for feat, r in target_corr.items():
        print(f"   - {feat:12s}: r = {r:+.4f}")

    print(
        "\n4. Key Interpretations:\n"
        "   - MedInc has the strongest positive correlation with MedHouseVal (r ~ +0.69),\n"
        "     confirming median household income is the primary linear predictor of house value.\n"
        "   - AveRooms and AveBedrms are strongly positively correlated (r ~ +0.85), as larger\n"
        "     homes naturally contain more bedrooms (potential multicollinearity).\n"
        "   - Latitude and Longitude have a very strong negative correlation (r ~ -0.92) due to\n"
        "     California's northwest-to-southeast coastline orientation.\n"
        "   - HouseAge and Population show mild negative correlation (r ~ -0.30), while\n"
        "     Population and AveOccup have negligible linear correlation with MedHouseVal."
    )


def main() -> None:
    print("=" * 75)
    print("Q2: Correlation Analysis & Pairwise Visualization (California Housing)")
    print("=" * 75)

    # 1. Load dataset
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.copy()

    # 2. Compute correlation matrix
    corr_matrix = df.corr(numeric_only=True)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print("\nCorrelation Matrix:")
    print(corr_matrix.round(3))

    # 3. Heatmap
    heatmap_path = OUTPUT_DIR / "q2_correlation_heatmap.png"
    plot_heatmap(corr_matrix, heatmap_path)
    print(f"\nSaved correlation heatmap to: {heatmap_path.name}")

    # 4. Identify strong positive and negative correlations (|r| >= 0.40)
    pos_pairs, neg_pairs = find_strong_correlations(corr_matrix, threshold=0.4)

    # 5. Pair plot for key selected features
    selected_features = ["MedInc", "AveRooms", "AveBedrms", "HouseAge", "Latitude", "MedHouseVal"]
    pairplot_path = OUTPUT_DIR / "q2_pairplot.png"
    print(f"Generating pair plot for features: {selected_features} ...")
    plot_pairplot(df, selected_features, pairplot_path)
    print(f"Saved pair plot to:           {pairplot_path.name}")

    # 6. Observations
    print_observations(corr_matrix, pos_pairs, neg_pairs)


if __name__ == "__main__":
    main()
