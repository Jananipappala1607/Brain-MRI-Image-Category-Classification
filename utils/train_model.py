
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report


def train_model(model, train_loader, test_loader, model_name, epochs=10):

    device = torch.device("cpu")
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print(f"\nTraining {model_name}...")
    
    for epoch in range(epochs):

        model.train()
        running_loss = 0.0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        average_loss = running_loss / len(train_loader)

        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Loss: {average_loss:.4f}"
        )

    # Evaluation
    model.eval()

    actual_labels = []
    predicted_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            actual_labels.extend(labels.numpy())
            predicted_labels.extend(predictions.numpy())

    accuracy = accuracy_score(actual_labels, predicted_labels)

    print("\nModel:", model_name)
    print("Test Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(
        classification_report(
            actual_labels,
            predicted_labels,
            labels=[0, 1],
            target_names=["Glioma", "No Tumor"],
            zero_division=0
        )
    )

    return model, accuracy
