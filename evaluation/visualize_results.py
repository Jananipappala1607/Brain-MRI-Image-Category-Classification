
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_FILE = PROJECT_DIR / "evaluation" / "evaluation_results.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"

# Read evaluation results
with open(RESULTS_FILE, "r", newline="") as file:
    results = list(csv.DictReader(file))

models = [row["Model"] for row in results]

accuracy = [float(row["Accuracy"]) * 100 for row in results]
precision = [float(row["Precision"]) * 100 for row in results]
recall = [float(row["Recall"]) * 100 for row in results]
f1_score = [float(row["F1 Score"]) * 100 for row in results]

# 1. Model Accuracy Comparison
plt.figure(figsize=(10, 6))
plt.bar(models, accuracy)
plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "accuracy_comparison.png")
plt.show()

# 2. Performance Metrics Comparison
x = np.arange(len(models))
width = 0.2

plt.figure(figsize=(11, 6))
plt.bar(x - 1.5 * width, accuracy, width, label="Accuracy")
plt.bar(x - 0.5 * width, precision, width, label="Precision")
plt.bar(x + 0.5 * width, recall, width, label="Recall")
plt.bar(x + 1.5 * width, f1_score, width, label="F1 Score")

plt.title("Performance Metrics Comparison")
plt.xlabel("Models")
plt.ylabel("Score (%)")
plt.xticks(x, models, rotation=20)
plt.ylim(0, 110)
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "performance_comparison.png")
plt.show()

# 3. Confusion Matrices
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
axes = axes.flatten()

for i, row in enumerate(results):
    cm = np.array([
        [int(row["Glioma Correct"]), int(row["Glioma Incorrect"])],
        [int(row["No Tumor Incorrect"]), int(row["No Tumor Correct"])]
    ])

    axes[i].imshow(cm, cmap="Blues")
    axes[i].set_title(row["Model"])
    axes[i].set_xlabel("Predicted Label")
    axes[i].set_ylabel("Actual Label")
    axes[i].set_xticks([0, 1])
    axes[i].set_yticks([0, 1])
    axes[i].set_xticklabels(["Glioma", "No Tumor"])
    axes[i].set_yticklabels(["Glioma", "No Tumor"])

    for r in range(2):
        for c in range(2):
            axes[i].text(c, r, str(cm[r, c]),
                         ha="center", va="center")

# Hide unused sixth plot
axes[5].axis("off")

plt.suptitle("Confusion Matrices of Five Models")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrices.png")
plt.show()

print("\nAll visualizations generated successfully!")
print("Check the outputs folder for the PNG files.")
