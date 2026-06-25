from torch import nn
import torch

class LinearHead(nn.Module):
    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)

    def forward(self, x):
        return self.fc(x)
    
class WeightedSumClassifier(nn.Module):
    def __init__(self, embed_dim: int, num_outputs: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_outputs),
        )

    def forward(self, X):
        scores = self.scorer(X).squeeze(-1)
        w = torch.softmax(scores, dim=1)
        pooled = torch.einsum("bs,bsc->bc", w, X)
        logits = self.head(pooled)
        return logits, w
class DeepMLPHead(nn.Module):
    def __init__(self, in_dim, n_classes, hidden_dims=(512, 256), dropout=0.3):
        super().__init__()

        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev, h),
                nn.LayerNorm(h),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            prev = h

        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
