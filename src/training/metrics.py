import torch
import torch.nn as nn

def accuracy_multiclass(logits: torch.Tensor, y: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return (pred == y).float().mean().item()

@torch.no_grad()
def macro_f1_at_threshold(logits: torch.Tensor, targets: torch.Tensor, thr: float = 0.5, eps: float = 1e-9):
    """
    logits: [N, C]
    targets: [N, C] in {0,1}
    Returns:
      macro_f1 (float), per_class_f1 (tensor [C]), (tp, fp, fn) tensors [C]
    """
    probs = torch.sigmoid(logits)
    pred = (probs >= thr).to(targets.dtype)

    tp = (pred * targets).sum(dim=0)
    fp = (pred * (1 - targets)).sum(dim=0)
    fn = ((1 - pred) * targets).sum(dim=0)

    f1 = (2 * tp) / (2 * tp + fp + fn + eps)
    return f1.mean().item(), f1, (tp, fp, fn)


@torch.no_grad()
def macro_f1_at_threshold_from_tensors(
    logits: torch.Tensor,
    targets: torch.Tensor,
    thr: float = 0.5,
    eps: float = 1e-9,
):
    """
    logits: [N, C]
    targets: [N, C] in {0,1}
    Returns: (macro_f1: float, per_class_f1: torch.Tensor[C])
    """
    probs = torch.sigmoid(logits)
    pred = (probs >= thr).to(targets.dtype)

    tp = (pred * targets).sum(dim=0)
    fp = (pred * (1 - targets)).sum(dim=0)
    fn = ((1 - pred) * targets).sum(dim=0)

    f1 = (2 * tp) / (2 * tp + fp + fn + eps)
    return f1.mean().item(), f1


class SoftDiceLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps
    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        num = 2 * (probs * targets).sum(dim=0)
        den = (probs + targets).sum(dim=0) + self.eps
        dice = num / den
        return 1 - dice.mean()
