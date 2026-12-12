
import torch
import torch.nn as nn
from torchvision import models


class ResNet18Model(nn.Module):

    def __init__(self):
        super(ResNet18Model, self).__init__()

        # Load pretrained ResNet18
        self.resnet = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        # Modify first convolution for grayscale images
        self.resnet.conv1 = nn.Conv2d(
            1, 64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        # Modify final layer for two classes
        self.resnet.fc = nn.Linear(
            self.resnet.fc.in_features,
            2
        )

    def forward(self, x):
        return self.resnet(x)


# Test ResNet18 architecture
if __name__ == "__main__":

    model = ResNet18Model()

    sample_input = torch.randn(4, 1, 128, 128)

    output = model(sample_input)

    print("ResNet18 Model:")
    print("\nInput shape:", sample_input.shape)
    print("Output shape:", output.shape)

    print("\nResNet18 model created successfully!")
