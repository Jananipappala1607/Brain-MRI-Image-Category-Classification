import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from models.mlp import MLP
from models.cnn import CNN
from models.resnet18_model import ResNet18Model
from models.cnn_lstm import CNNLSTM
from models.vit import VisionTransformer

st.title("Brain MRI Image Classification")
st.write("Upload a brain MRI image to predict its category.")

uploaded_file = st.file_uploader(
    "Choose an MRI image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded MRI Image", width=300)

    if st.button("Predict"):

        transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        image_tensor = transform(image).unsqueeze(0)

        models = {
            "MLP": (MLP, "mlp_model.pth"),
            "CNN": (CNN, "cnn_model.pth"),
            "ResNet18": (ResNet18Model, "resnet18_model.pth"),
            "CNN + LSTM": (CNNLSTM, "cnn_lstm_model.pth"),
            "Vision Transformer": (VisionTransformer, "vit_model.pth")
        }

        st.subheader("Prediction Results")

        for name, (model_class, file_name) in models.items():

            model = model_class()
            model_path = PROJECT_DIR / "outputs" / file_name

            state_dict = torch.load(
                model_path,
                map_location="cpu",
                weights_only=True
            )

            model.load_state_dict(state_dict)
            model.eval()

            with torch.no_grad():
                output = model(image_tensor)
                probabilities = F.softmax(output, dim=1)
                confidence, predicted = torch.max(probabilities, dim=1)

            classes = ["Glioma", "No Tumor"]

            st.write("**" + name + "**")
            st.write("Prediction:", classes[predicted.item()])
            st.write("Confidence:", f"{confidence.item() * 100:.2f}%")
            st.divider()

        st.caption("Educational prototype only. Not intended for medical diagnosis.")
