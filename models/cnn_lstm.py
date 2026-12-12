
import torch
import torch.nn as nn


class CNNLSTM(nn.Module):

    def __init__(self):
        super(CNNLSTM, self).__init__()

        # CNN feature extractor
        self.cnn = nn.Sequential(

            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Reduce feature map to 8 x 8
            nn.AdaptiveAvgPool2d((8, 8))
        )

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=128,
            num_layers=1,
            batch_first=True
        )

        # Classification layer
        self.fc = nn.Linear(128, 2)

    def forward(self, x):

        # Extract CNN features
        x = self.cnn(x)

        # Convert feature map into sequence
        x = x.flatten(2)

        # Change dimensions to batch, sequence, features
        x = x.transpose(1, 2)

        # LSTM processing
        output, (hidden, cell) = self.lstm(x)

        # Use final hidden state
        x = hidden[-1]

        # Classification
        x = self.fc(x)

        return x


# Test CNN + LSTM
if __name__ == "__main__":

    model = CNNLSTM()

    sample_input = torch.randn(4, 1, 128, 128)

    output = model(sample_input)

    print("CNN + LSTM Model:")
    print("\nInput shape:", sample_input.shape)
    print("Output shape:", output.shape)

    print("\nCNN + LSTM model created successfully!")
