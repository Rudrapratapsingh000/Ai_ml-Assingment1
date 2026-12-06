"""
Q4. Implementation of Find-S Algorithm

Reads training examples from 'q4_training_data.csv', initializes the most
specific hypothesis, applies the Find-S algorithm step-by-step, and prints
the hypothesis after each training example as well as the final hypothesis.
"""

import csv
from pathlib import Path


def load_training_data(csv_path: Path) -> tuple[list[str], list[tuple[list[str], str]]]:
    """Load feature names and (attributes, target) examples from a CSV file."""
    with csv_path.open(mode="r", newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        header = next(reader)
        attributes = header[:-1]
        examples = [(row[:-1], row[-1].strip()) for row in reader if row]
    return attributes, examples


def find_s(
    attributes: list[str],
    examples: list[tuple[list[str], str]],
    positive_label: str = "Yes",
) -> list[str]:
    """Run the Find-S algorithm and display the hypothesis after each example."""
    # Step 3: Initialize the most specific hypothesis in H
    hypothesis = ["\u00d8"] * len(attributes)
    print(f"Attributes: {attributes}")
    print(f"Initial Hypothesis (h0): {hypothesis}\n")

    for idx, (features, target) in enumerate(examples, start=1):
        print(f"Example {idx}: {features} -> Target: {target}")
        if target.lower() == positive_label.lower():
            for attr_idx, value in enumerate(features):
                if hypothesis[attr_idx] == "\u00d8":
                    hypothesis[attr_idx] = value
                elif hypothesis[attr_idx] != value:
                    hypothesis[attr_idx] = "?"
            print(f"  [Positive example] Updated Hypothesis (h{idx}): {hypothesis}")
        else:
            print(f"  [Negative example ignored] Hypothesis (h{idx}): {hypothesis}")

    return hypothesis


def main() -> None:
    csv_path = Path(__file__).resolve().parent / "q4_training_data.csv"
    attributes, examples = load_training_data(csv_path)

    print("=" * 65)
    print("Q4: Find-S Algorithm")
    print("=" * 65)
    print(f"Loaded {len(examples)} training examples from: {csv_path.name}\n")

    final_hypothesis = find_s(attributes, examples)

    print("\n" + "-" * 65)
    print(f"Final Most Specific Hypothesis: {final_hypothesis}")
    print("Interpretation:")
    for attr, val in zip(attributes, final_hypothesis):
        meaning = "Any value accepted (?)" if val == "?" else f"Must be '{val}'"
        print(f"  - {attr}: {meaning}")
    print("-" * 65)


if __name__ == "__main__":
    main()
