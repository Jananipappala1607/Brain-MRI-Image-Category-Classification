
import sys
from pathlib import Path
import csv
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

# Import all five models
from models.mlp import MLP
from models.cnn import CNN
from models.resnet18_model import ResNet18Model
from models.cnn_lstm import CNNLSTM
from models.vit import VisionTransformer

from utils.dataset_loader import test_loader

DEVICE = torch.device("cpu")

# Model names and saved files
models_to_evaluate = {
    "MLP": (MLP, "mlp_model.pth"),
    "CNN": (CNN, "cnn_model.pth"),
    "ResNet18": (ResNet18Model, "resnet18_model.pth"),
    "CNN + LSTM": (CNNLSTM, "cnn_lstm_model.pth"),
    "Vision Transformer": (VisionTransformer, "vit_model.pth")
}

results = []

print("\n========== MODEL EVALUATION ==========\n")

for model_name, (model_class, file_name) in models_to_evaluate.items():

    print(f"\nEvaluating {model_name}...")

    model = model_class().to(DEVICE)

    model_path = PROJECT_DIR / "outputs" / file_name
    state_dict = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    actual_labels = []
    predicted_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(DEVICE))
            predictions = torch.argmax(outputs, dim=1)

            actual_labels.extend(labels.tolist())
            predicted_labels.extend(predictions.cpu().tolist())

    accuracy = accuracy_score(actual_labels, predicted_labels)
    precision = precision_score(
        actual_labels, predicted_labels,
        zero_division=0
    )
    recall = recall_score(
        actual_labels, predicted_labels,
        zero_division=0
    )
    f1 = f1_score(
        actual_labels, predicted_labels,
        zero_division=0
    )

    cm = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=[0, 1]
    )

    results.append({
        "Model": model_name,
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1 Score": round(f1, 4),
        "Glioma Correct": int(cm[0][0]),
        "Glioma Incorrect": int(cm[0][1]),
        "No Tumor Incorrect": int(cm[1][0]),
        "No Tumor Correct": int(cm[1][1])
    })

    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)

# Save results to CSV
output_file = PROJECT_DIR / "evaluation" / "evaluation_results.csv"

with open(output_file, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\n========== EVALUATION COMPLETED ==========")
print(f"Results saved to: {output_file}")
