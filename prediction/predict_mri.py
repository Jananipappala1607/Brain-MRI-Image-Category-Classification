
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tkinter import Tk, filedialog

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from models.mlp import MLP
from models.cnn import CNN
from models.resnet18_model import ResNet18Model
from models.cnn_lstm import CNNLSTM
from models.vit import VisionTransformer

DEVICE = torch.device("cpu")

CLASS_NAMES = ["Glioma", "No Tumor"]

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# Model details
models_to_load = {
    "MLP": (MLP, "mlp_model.pth"),
    "CNN": (CNN, "cnn_model.pth"),
    "ResNet18": (ResNet18Model, "resnet18_model.pth"),
    "CNN + LSTM": (CNNLSTM, "cnn_lstm_model.pth"),
    "Vision Transformer": (VisionTransformer, "vit_model.pth")
}

# Select MRI image
root = Tk()
root.withdraw()

image_path = filedialog.askopenfilename(
    title="Select Brain MRI Image",
    filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
)

root.destroy()

if not image_path:
    print("No image selected.")
    sys.exit()

# Load image
image = Image.open(image_path).convert("RGB")
image_tensor = transform(image).unsqueeze(0).to(DEVICE)

print("\nSelected MRI Image:", image_path)
print("\n========== PREDICTION RESULTS ==========")

# Run prediction using all five models
for model_name, (model_class, file_name) in models_to_load.items():

    model = model_class().to(DEVICE)

    model_path = PROJECT_DIR / "outputs" / file_name

    state_dict = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        output = model(image_tensor)
        probabilities = F.softmax(output, dim=1)

        confidence, predicted_class = torch.max(
            probabilities, dim=1
        )

    prediction = CLASS_NAMES[predicted_class.item()]
    confidence_value = confidence.item() * 100

    print(f"\nModel: {model_name}")
    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence_value:.2f}%")

print("\n========== PREDICTION COMPLETED ==========")
