"""
Q3. Dimensionality Reduction Using Principal Component Analysis (PCA)
Implements PCA on the Iris dataset:
1. Loads the Iris dataset (4 numerical features).
2. Standardizes the features using StandardScaler.
3. Reduces dimensionality from 4 features to 2 principal components.
4. Calculates and displays the explained variance ratio and loadings.
5. Visualizes the 2D PCA-transformed dataset in a scatter plot.
6. Prints an analysis of how PCA retains information while reducing dimensions.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_pca_scatter(
    pca_df: pd.DataFrame,
    explained_ratio: np.ndarray,
    save_path: Path,
) -> None:
    """Plot and save a 2D scatter plot of the PCA-transformed Iris dataset."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 6.5))

    palette = {"setosa": "#2b6cb0", "versicolor": "#dd6b20", "virginica": "#2f855a"}
    markers = {"setosa": "o", "versicolor": "s", "virginica": "^"}

    for species in pca_df["Species"].unique():
        subset = pca_df[pca_df["Species"] == species]
        ax.scatter(
            subset["PC1"],
            subset["PC2"],
            label=species.capitalize(),
            color=palette.get(species, "#4a5568"),
            marker=markers.get(species, "o"),
            s=65,
            alpha=0.85,
            edgecolors="white",
            linewidth=0.6,
        )

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_xlabel(f"Principal Component 1 ({explained_ratio[0] * 100:.2f}% Variance)", fontsize=11)
    ax.set_ylabel(f"Principal Component 2 ({explained_ratio[1] * 100:.2f}% Variance)", fontsize=11)
    ax.set_title(
        f"Q3: 2D PCA of Iris Dataset (Total Variance Retained: {explained_ratio.sum() * 100:.2f}%)",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    ax.legend(title="Iris Species", frameon=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def main() -> None:
    print("=" * 75)
    print("Q3: Dimensionality Reduction Using PCA (Iris Dataset)")
    print("=" * 75)

    # 1. Load Iris dataset
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target
    target_names = iris.target_names
    print(f"Original dataset shape: {X.shape[0]} samples x {X.shape[1]} features")
    print(f"Features: {list(X.columns)}")
    print(f"Classes:  {list(target_names)}")

    # 2. Standardize the dataset (mean=0, std=1) before PCA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("\nStandardized feature means (approx 0):", np.round(X_scaled.mean(axis=0), 6))
    print("Standardized feature stds  (approx 1):", np.round(X_scaled.std(axis=0), 6))

    # 3. Apply PCA to reduce from 4 features to 2
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    print(f"\nTransformed dataset shape: {X_pca.shape[0]} samples x {X_pca.shape[1]} components")

    # 4. Explained variance ratio & component loadings
    explained_ratio = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_ratio)
    print("\nExplained Variance Ratio:")
    for i, ratio in enumerate(explained_ratio, start=1):
        print(f"  - PC{i}: {ratio:.6f} ({ratio * 100:.2f}%)")
    print(f"  - Cumulative (PC1 + PC2): {cumulative_variance[-1]:.6f} ({cumulative_variance[-1] * 100:.2f}%)")

    loadings = pd.DataFrame(
        pca.components_.T,
        index=X.columns,
        columns=["PC1", "PC2"],
    )
    print("\nPrincipal Component Loadings (feature weights):")
    print(loadings.round(4))

    # 5. Visualize in 2D scatter plot
    pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
    pca_df["Species"] = [target_names[label] for label in y]
    plot_path = OUTPUT_DIR / "q3_pca_iris.png"
    plot_pca_scatter(pca_df, explained_ratio, plot_path)
    print(f"\nSaved 2D PCA scatter plot to: {plot_path.name}")

    # 6. Analysis of how PCA reduces dimensionality while retaining information
    print("\n" + "=" * 75)
    print("ANALYSIS: HOW PCA REDUCES DIMENSIONALITY WHILE RETAINING INFORMATION")
    print("=" * 75)
    print(
        f"1. High Variance Retention: Reducing 4 features to 2 principal components\n"
        f"   retains {cumulative_variance[-1] * 100:.2f}% of the dataset's total variance\n"
        f"   (PC1: {explained_ratio[0] * 100:.2f}%, PC2: {explained_ratio[1] * 100:.2f}%), losing only\n"
        f"   {(1.0 - cumulative_variance[-1]) * 100:.2f}% of variance.\n"
        "2. Orthogonal Projection: PCA transforms correlated original features (such as\n"
        "   petal length, petal width, and sepal length) into uncorrelated orthogonal axes\n"
        "   ordered by descending variance.\n"
        "3. Why Standardization Matters: Because sepal and petal measurements have different\n"
        "   scales/variances, StandardScaler prevents wider-range features from dominating PC1.\n"
        "4. Class Separability Preserved: In the 2D scatter plot, Setosa is completely linearly\n"
        "   separated along PC1, while Versicolor and Virginica remain mostly distinguishable\n"
        "   with minimal overlap—demonstrating that 2D visualization and downstream modeling\n"
        "   preserve the essential structure of the 4D dataset."
    )


if __name__ == "__main__":
    main()
