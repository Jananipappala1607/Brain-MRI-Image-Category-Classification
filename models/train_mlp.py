
import sys
from pathlib import Path

# Add project root to Python path
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from models.mlp import MLP
from utils.dataset_loader import train_loader, test_loader
from utils.train_model import train_model

import torch

# Create MLP model
model = MLP()

# Train and evaluate
trained_model, accuracy = train_model(
    model=model,
    train_loader=train_loader,
    test_loader=test_loader,
    model_name="MLP",
    epochs=10
)

# Save trained model
torch.save(
    trained_model.state_dict(),
    PROJECT_DIR / "outputs" / "mlp_model.pth"
)

print("\nMLP model saved successfully!")
