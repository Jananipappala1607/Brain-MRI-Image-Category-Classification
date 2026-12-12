
import sys
from pathlib import Path
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from models.cnn_lstm import CNNLSTM
from utils.dataset_loader import train_loader, test_loader
from utils.train_model import train_model

# Create CNN + LSTM model
model = CNNLSTM()

# Train and evaluate
trained_model, accuracy = train_model(
    model=model,
    train_loader=train_loader,
    test_loader=test_loader,
    model_name="CNN + LSTM",
    epochs=10
)

# Save trained model
torch.save(
    trained_model.state_dict(),
    PROJECT_DIR / "outputs" / "cnn_lstm_model.pth"
)

print("\nCNN + LSTM model saved successfully!")
