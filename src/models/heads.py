import torch
from torch import nn


class LinearHead(nn.Module):
    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)

    def forward(self, x):
        return self.fc(x)


class Milk10kHead(nn.Module):
    def __init__(
        self,
        image_hidden_dim: int,
        metadata_hidden_dim: int,
        fusion_hidden_dim: int,
        dropout: float,
        image_dim: int,
        image_metadata_dim: int,
        metadata_dim: int,
        n_images: int,
        n_classes: int,
    ):
        super().__init__()
        self.image_dim = int(image_dim)
        self.image_metadata_dim = int(image_metadata_dim)
        self.metadata_dim = int(metadata_dim)
        self.n_images = int(n_images)
        self.expected_dim = self.n_images * (self.image_dim + self.image_metadata_dim) + self.metadata_dim

        self.image_tower = nn.Sequential(
            nn.Linear(self.image_dim + self.image_metadata_dim, image_hidden_dim),
            nn.LayerNorm(image_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.metadata_tower = nn.Sequential(
            nn.Linear(self.metadata_dim, metadata_hidden_dim),
            nn.LayerNorm(metadata_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fusion = nn.Sequential(
            nn.Linear(self.n_images * image_hidden_dim + metadata_hidden_dim, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out = nn.Linear(fusion_hidden_dim, n_classes)

    def forward(self, x):
        if x.shape[-1] != self.expected_dim:
            raise ValueError(f"Expected input dim {self.expected_dim}, got {x.shape[-1]}")

        image_features = []
        offset = 0
        for _ in range(self.n_images):
            image = x[:, offset:offset + self.image_dim]
            offset += self.image_dim
            image_metadata = x[:, offset:offset + self.image_metadata_dim]
            offset += self.image_metadata_dim
            image_features.append(self.image_tower(torch.cat([image, image_metadata], dim=1)))

        metadata = x[:, offset:offset + self.metadata_dim]
        metadata_features = self.metadata_tower(metadata)
        fused = torch.cat(image_features + [metadata_features], dim=1)
        return self.out(self.fusion(fused))
