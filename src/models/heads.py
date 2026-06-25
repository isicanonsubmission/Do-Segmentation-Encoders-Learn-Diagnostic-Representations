from torch import nn
import torch

class LinearHead(nn.Module):
    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)

    def forward(self, x):
        return self.fc(x)
    

class Milk10kHead(nn.Module):
    def __init__(
            self, 
            image_hidden_dim, 
            metadata_hidden_dim, 
            fusion_hidden_dim, 
            dropout, 
            image_dim = 768, 
            image_metadata_dim=7, 
            metadata_dim=4, 
            n_images=2, 
            n_classes=11
    ):
        super().__init__()
        self.image_dim = image_dim
        self.image_metadata_dim = image_metadata_dim
        self.metadata_dim = metadata_dim
        self.image_towers = []
        self.n_images = n_images
        self.total_image_dim = self.image_dim+self.image_metadata_dim
        self.n_classes = n_classes
        # Image towers
        for _ in range(self.n_images):
            tower = nn.Sequential(
                nn.LayerNorm(self.total_image_dim),
                nn.Linear(self.total_image_dim, image_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
                )
            self.image_towers.append(tower)
        self.image_towers = nn.ModuleList(self.image_towers)
        # Metadata MLP for normalization
        self.metadata_mlp = nn.Sequential(
            nn.LayerNorm(self.metadata_dim),
            nn.Linear(self.metadata_dim, metadata_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        # Fusion MLP
        fusion_in_dim = metadata_hidden_dim+n_images*image_hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(fusion_in_dim),
            nn.Linear(fusion_in_dim, fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        # Logit outpu9t
        self.out = nn.Linear(fusion_hidden_dim, n_classes)


    def forward(self, x):
        # x: [B, 2*(image_dim+image_meta_dim)+metadata_dim]
        B, D = x.shape
        expected = self.n_images * self.total_image_dim + self.metadata_dim
        if D != expected:
            raise ValueError(f"Expected input dim {expected}, got {D}")
        
        intermediate_result = []
        for index, tower in enumerate(self.image_towers):
            image = x[:,index*self.total_image_dim:(index+1)*self.total_image_dim]
            image_intermediate = tower(image)
            intermediate_result.append(image_intermediate)
        intermediate_metadata = self.metadata_mlp(x[:,self.total_image_dim*self.n_images:])
        intermediate_result.append(intermediate_metadata)
        fused = torch.cat(intermediate_result, dim=-1)
        hidden = self.fusion_mlp(fused)
        logits = self.out(hidden)
        return logits
