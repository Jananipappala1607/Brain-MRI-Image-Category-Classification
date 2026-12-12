
import sys
from pathlib import Path
import torch

# Add project root to Python path
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from models.cnn import CNN
from utils.dataset_loader import train_loader, test_loader
from utils.train_model import train_model

# Create CNN model
model = CNN()

# Train and evaluate
trained_model, accuracy = train_model(
    model=model,
    train_loader=train_loader,
    test_loader=test_loader,
    model_name="CNN",
    epochs=10
)

# Save trained model
torch.save(
    trained_model.state_dict(),
    PROJECT_DIR / "outputs" / "cnn_model.pth"
)

print("\nCNN model saved successfully!")
