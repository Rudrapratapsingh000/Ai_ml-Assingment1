"""
Q5. Classification Using K-Nearest Neighbour (KNN)
1. Generates 100 random values of x in [0, 1].
2. Uses the first 50 values as training data.
3. Assigns labels to training points: Class 1 if x <= 0.5 else Class 2.
4. Uses the remaining 50 values as test data.
5. Classifies test data using KNN for K = 1, 2, 3, 4, 5, 20, 30.
6. Compares classification results across all seven values of K.
7. Visualizes training points and predicted test points using scatter plots.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
K_VALUES = [1, 2, 3, 4, 5, 20, 30]


def assign_rule_labels(x: np.ndarray) -> np.ndarray:
    """Assign Class 1 if x <= 0.5, else Class 2."""
    return np.where(x <= 0.5, 1, 2)


def plot_knn_results(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    predictions: dict[int, np.ndarray],
    accuracies: dict[int, float],
    save_path: Path,
) -> None:
    """Visualize training points, predicted test points for each K, and accuracy comparison."""
    fig, axes = plt.subplots(4, 2, figsize=(14, 15))
    axes = axes.ravel()

    train_c1 = x_train[y_train == 1]
    train_c2 = x_train[y_train == 2]

    for idx, k in enumerate(K_VALUES):
        ax = axes[idx]
        y_pred = predictions[k]
        test_c1 = x_test[y_pred == 1]
        test_c2 = x_test[y_pred == 2]

        # Plot training points on y = 0.25 and test predictions on y = -0.25 for clarity
        ax.scatter(
            train_c1,
            np.full_like(train_c1, 0.25),
            color="#2b6cb0",
            marker="o",
            s=45,
            alpha=0.8,
            label="Train: Class 1 (x <= 0.5)",
        )
        ax.scatter(
            train_c2,
            np.full_like(train_c2, 0.25),
            color="#dd6b20",
            marker="o",
            s=45,
            alpha=0.8,
            label="Train: Class 2 (x > 0.5)",
        )
        ax.scatter(
            test_c1,
            np.full_like(test_c1, -0.25),
            color="#2b6cb0",
            marker="^",
            s=55,
            alpha=0.9,
            edgecolors="black",
            linewidth=0.5,
            label="Test Pred: Class 1",
        )
        ax.scatter(
            test_c2,
            np.full_like(test_c2, -0.25),
            color="#dd6b20",
            marker="^",
            s=55,
            alpha=0.9,
            edgecolors="black",
            linewidth=0.5,
            label="Test Pred: Class 2",
        )

        ax.axvline(0.5, color="#e53e3e", linestyle="--", linewidth=1.2, label="True Boundary (x = 0.5)")
        ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
        ax.set_yticks([0.25, -0.25])
        ax.set_yticklabels(["Train", "Test Pred"])
        ax.set_ylim(-0.65, 0.65)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xlabel("x value")
        ax.set_title(f"KNN (K = {k}) | Rule-Match Accuracy: {accuracies[k] * 100:.1f}%", fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        if idx == 0:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.38), ncol=3, fontsize=8, frameon=True)

    # 8th subplot: Accuracy vs K summary
    ax_acc = axes[-1]
    k_labels = [str(k) for k in K_VALUES]
    acc_pcts = [accuracies[k] * 100.0 for k in K_VALUES]
    bars = ax_acc.bar(k_labels, acc_pcts, color="#319795", edgecolor="black", linewidth=0.6)
    for bar, pct in zip(bars, acc_pcts):
        ax_acc.text(bar.get_x() + bar.get_width() / 2, pct + 1.2, f"{pct:.1f}%", ha="center", fontsize=9)
    ax_acc.set_ylim(0, 112)
    ax_acc.set_xlabel("Number of Neighbours (K)")
    ax_acc.set_ylabel("Accuracy vs. x <= 0.5 Rule (%)")
    ax_acc.set_title("Classification Accuracy Across K Values", fontweight="bold")
    ax_acc.grid(axis="y", alpha=0.3)

    fig.suptitle("Q5: 1D KNN Classification (Train: first 50, Test: remaining 50)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def main() -> None:
    print("=" * 75)
    print("Q5: Classification Using K-Nearest Neighbour (KNN)")
    print("=" * 75)

    # 1. Generate 100 random values of x in [0, 1]
    rng = np.random.default_rng(42)
    x = rng.uniform(0.0, 1.0, size=100)

    # 2 & 3. First 50 values as training data with threshold labels
    x_train = x[:50]
    y_train = assign_rule_labels(x_train)

    # 4. Remaining 50 values as test data (and ground-truth rule labels for comparison)
    x_test = x[50:]
    y_test_true = assign_rule_labels(x_test)

    print(f"Training samples: {len(x_train)} (Class 1: {np.sum(y_train == 1)}, Class 2: {np.sum(y_train == 2)})")
    print(f"Test samples:     {len(x_test)} (True rule -> Class 1: {np.sum(y_test_true == 1)}, Class 2: {np.sum(y_test_true == 2)})")

    # Reshape 1D values into 2D feature matrices for scikit-learn
    X_train_2d = x_train.reshape(-1, 1)
    X_test_2d = x_test.reshape(-1, 1)

    predictions: dict[int, np.ndarray] = {}
    accuracies: dict[int, float] = {}
    summary_rows = []

    # 5 & 6. Classify test data for K = 1, 2, 3, 4, 5, 20, 30
    for k in K_VALUES:
        knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
        knn.fit(X_train_2d, y_train)
        y_pred = knn.predict(X_test_2d)
        acc = accuracy_score(y_test_true, y_pred)

        predictions[k] = y_pred
        accuracies[k] = acc
        misclassified = int(np.sum(y_pred != y_test_true))

        summary_rows.append(
            {
                "K": k,
                "Pred_Class_1": int(np.sum(y_pred == 1)),
                "Pred_Class_2": int(np.sum(y_pred == 2)),
                "Correct": len(x_test) - misclassified,
                "Misclassified": misclassified,
                "Accuracy_Pct": round(acc * 100.0, 2),
            }
        )

    # 7. Compare classification results across K values
    summary_df = pd.DataFrame(summary_rows)
    print("\nComparison of Classification Results Across K Values:")
    print(summary_df.to_string(index=False))

    # Show detailed predictions per test point for each K
    pred_table = pd.DataFrame({"x_test": np.round(x_test, 4), "True_Class": y_test_true})
    for k in K_VALUES:
        pred_table[f"K={k}"] = predictions[k]
    print("\nSample Test Predictions (first 15 test points):")
    print(pred_table.head(15).to_string(index=False))

    # Highlight points where predictions differ across K values
    pred_matrix = np.column_stack([predictions[k] for k in K_VALUES])
    disagreement_mask = np.ptp(pred_matrix, axis=1) > 0
    print(f"\nTest points whose predicted class changes across K: {int(np.sum(disagreement_mask))} / {len(x_test)}")
    if np.any(disagreement_mask):
        print(pred_table[disagreement_mask].to_string(index=False))

    # 8. Visualize training points and predicted test points
    plot_path = OUTPUT_DIR / "q5_knn_scatter.png"
    plot_knn_results(x_train, y_train, x_test, predictions, accuracies, plot_path)
    print(f"\nSaved KNN scatter visualization to: {plot_path.name}")


if __name__ == "__main__":
    main()
