
import torch
import torch.nn as nn


class VisionTransformer(nn.Module):

    def __init__(self):
        super(VisionTransformer, self).__init__()

        # ViT configuration
        self.image_size = 128
        self.patch_size = 16
        self.num_patches = 64
        self.embedding_dim = 128

        # Convert image patches into embeddings
        self.patch_embedding = nn.Conv2d(
            in_channels=1,
            out_channels=self.embedding_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size
        )

        # Learnable classification token
        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, self.embedding_dim)
        )

        # Learnable positional embeddings
        self.position_embedding = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, self.embedding_dim)
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embedding_dim,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.embedding_dim),
            nn.Linear(self.embedding_dim, 2)
        )

    def forward(self, x):

        # Patch embedding
        x = self.patch_embedding(x)

        # Convert feature map into patch sequence
        x = x.flatten(2).transpose(1, 2)

        # Add classification token
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)

        x = torch.cat((cls_tokens, x), dim=1)

        # Add positional embeddings
        x = x + self.position_embedding

        # Transformer encoder
        x = self.transformer(x)

        # Extract classification token
        x = x[:, 0]

        # Classification
        x = self.classifier(x)

        return x


# Test Vision Transformer
if __name__ == "__main__":

    model = VisionTransformer()

    sample_input = torch.randn(4, 1, 128, 128)

    output = model(sample_input)

    print("Vision Transformer Model:")
    print("\nInput shape:", sample_input.shape)
    print("Output shape:", output.shape)

    print("\nVision Transformer created successfully!")
