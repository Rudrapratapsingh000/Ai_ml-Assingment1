"""
Q1. Exploratory Data Analysis and Outlier Detection
Using the California Housing dataset, performs EDA:
1. Loads the California Housing dataset.
2. Identifies all numerical features and prints summary statistics.
3. Generates histograms for all numerical features.
4. Generates box plots for all numerical features.
5. Identifies and analyzes potential outliers using the IQR method.
6. Prints observations about feature distributions and outliers.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import fetch_california_housing


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def analyze_outliers_iqr(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Compute IQR bounds, outlier counts, percentages, and skewness per feature."""
    rows = []
    n_rows = len(df)
    for col in columns:
        series = df[col]
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outliers = series[(series < lower_bound) | (series > upper_bound)]
        rows.append(
            {
                "Feature": col,
                "Q1": q1,
                "Median": series.median(),
                "Q3": q3,
                "IQR": iqr,
                "Lower_Bound": lower_bound,
                "Upper_Bound": upper_bound,
                "Outlier_Count": len(outliers),
                "Outlier_Pct": (len(outliers) / n_rows) * 100.0,
                "Min": series.min(),
                "Max": series.max(),
                "Skewness": series.skew(),
            }
        )
    return pd.DataFrame(rows)


def plot_histograms(df: pd.DataFrame, columns: list[str], save_path: Path) -> None:
    """Plot and save a grid of histograms with KDE curves for all numerical features."""
    sns.set_theme(style="whitegrid")
    n_cols = 3
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = np.asarray(axes).ravel()

    for ax, col in zip(axes, columns):
        sns.histplot(df[col], bins=40, kde=True, ax=ax, color="#2b6cb0", edgecolor="white")
        ax.set_title(f"Distribution of {col}", fontsize=11, fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")

    for ax in axes[len(columns) :]:
        ax.set_visible(False)

    fig.suptitle("Q1: Histograms of California Housing Numerical Features", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_boxplots(df: pd.DataFrame, columns: list[str], save_path: Path) -> None:
    """Plot and save a grid of box plots for all numerical features."""
    sns.set_theme(style="whitegrid")
    n_cols = 3
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3.8 * n_rows))
    axes = np.asarray(axes).ravel()

    for ax, col in zip(axes, columns):
        sns.boxplot(x=df[col], ax=ax, color="#48bb78", fliersize=2.5)
        ax.set_title(f"Box Plot of {col}", fontsize=11, fontweight="bold")
        ax.set_xlabel(col)

    for ax in axes[len(columns) :]:
        ax.set_visible(False)

    fig.suptitle("Q1: Box Plots of California Housing Numerical Features", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def print_observations(outlier_df: pd.DataFrame) -> None:
    """Print structured observations about distributions and outliers."""
    right_skewed = outlier_df[outlier_df["Skewness"] > 1.0]["Feature"].tolist()
    most_outliers = outlier_df.sort_values("Outlier_Pct", ascending=False).head(3)
    zero_outliers = outlier_df[outlier_df["Outlier_Count"] == 0]["Feature"].tolist()

    print("\n" + "=" * 75)
    print("OBSERVATIONS ON DISTRIBUTIONS AND OUTLIERS")
    print("=" * 75)
    print(f"1. Heavily right-skewed features (skewness > 1.0): {', '.join(right_skewed)}.")
    print(
        "   - AveRooms, AveBedrms, Population, and AveOccup show extreme upper-tail values\n"
        "     (e.g., AveOccup and AveRooms reach very large block-group averages), which compress\n"
        "     the main body of their histograms and box plots."
    )
    print("2. Features with the highest percentage of IQR outliers:")
    for _, row in most_outliers.iterrows():
        print(
            f"   - {row['Feature']}: {int(row['Outlier_Count'])} outliers "
            f"({row['Outlier_Pct']:.2f}%), range [{row['Min']:.2f}, {row['Max']:.2f}]"
        )
    print(
        f"3. Features with zero IQR outliers: {', '.join(zero_outliers) if zero_outliers else 'None'}.\n"
        "   - HouseAge and geographic coordinates (Latitude, Longitude) are bounded by\n"
        "     California's geography and census caps (HouseAge max = 52)."
    )
    print(
        "4. Capping / censoring effects visible in histograms:\n"
        "   - HouseAge shows a spike at 52.0 years, and the target MedHouseVal shows a spike\n"
        "     at 5.00001 ($500,000), indicating top-coding in the original census dataset."
    )
    print(
        "5. Latitude and Longitude exhibit bimodal distributions reflecting the two major\n"
        "   population clusters in California: the Los Angeles / San Diego area and the SF Bay Area."
    )


def main() -> None:
    print("=" * 75)
    print("Q1: Exploratory Data Analysis & Outlier Detection (California Housing)")
    print("=" * 75)

    # 1. Load dataset
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.copy()
    print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")

    # 2. Identify all numerical features
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    print("\nNumerical columns identified:")
    for col in numerical_cols:
        role = "Target" if col == "MedHouseVal" else "Feature"
        print(f"  - {col:12s} ({df[col].dtype}) [{role}]")

    print("\nDescriptive Statistics:")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print(df[numerical_cols].describe().round(3))

    # 3 & 4. Generate histograms and box plots
    hist_path = OUTPUT_DIR / "q1_histograms.png"
    box_path = OUTPUT_DIR / "q1_boxplots.png"
    plot_histograms(df, numerical_cols, hist_path)
    plot_boxplots(df, numerical_cols, box_path)
    print(f"\nSaved histograms to: {hist_path.name}")
    print(f"Saved box plots to:  {box_path.name}")

    # 5. Identify and analyze potential outliers
    outlier_df = analyze_outliers_iqr(df, numerical_cols)
    print("\nIQR Outlier Analysis:")
    print(outlier_df.round(3).to_string(index=False))

    # 6. Observations
    print_observations(outlier_df)


if __name__ == "__main__":
    main()
