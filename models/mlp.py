
import torch
import torch.nn as nn


class MLP(nn.Module):

    def __init__(self):
        super(MLP, self).__init__()

        self.network = nn.Sequential(

            # Convert image into a vector
            nn.Flatten(),

            # First hidden layer
            nn.Linear(128 * 128, 512),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Second hidden layer
            nn.Linear(512, 128),
            nn.ReLU(),

            # Output layer
            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.network(x)


# Test the model
if __name__ == "__main__":

    model = MLP()

    sample_input = torch.randn(4, 1, 128, 128)

    output = model(sample_input)

    print("MLP Model:")
    print(model)

    print("\nInput shape:", sample_input.shape)
    print("Output shape:", output.shape)

    print("\nMLP model created successfully!")
