import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
import numpy as np
import torch.nn as nn

@torch.no_grad()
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


@torch.no_grad()
def compute_epoch_metrics_classification(y_true, y_pred, multilabel: bool):

    metrics = {}

    if multilabel:
        metrics["accuracy"] = float((y_true == y_pred).mean())
        metrics["macro_f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        metrics["selection_metric"] = metrics["macro_f1"]
        metrics["selection_name"] = "macro_f1"
        return metrics

    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["macro_f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    n_classes = int(np.max(y_true)) + 1 if len(y_true) > 0 else 0
    if n_classes == 2:
        metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
        metrics["selection_metric"] = metrics["balanced_accuracy"]
        metrics["selection_name"] = "balanced_accuracy"
    else:
        metrics["selection_metric"] = metrics["macro_f1"]
        metrics["selection_name"] = "macro_f1"

    return metrics

@torch.no_grad()
def classification_report_after_run(model, loader, device, multilabel: bool, thresh: float = 0.5, label_names=None):
    """
    For multiclass: uses argmax over logits -> y_pred (N,)
    For multilabel: uses sigmoid + threshold -> y_pred (N,K)
    Prints sklearn classification_report and returns (y_true, y_pred).
    """
    try:
        from sklearn.metrics import classification_report, confusion_matrix
    except ImportError as e:
        raise ImportError(
            "scikit-learn is required for classification_report. "
            "Install with: pip install scikit-learn"
        ) from e

    model.eval()

    ys_true = []
    ys_pred = []

    for X, y in loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits, _ = model(X)

        if multilabel:
            # y: (B,K) float {0,1}
            probs = torch.sigmoid(logits)
            pred = (probs >= thresh).to(y.dtype)

            ys_true.append(y.detach().cpu())
            ys_pred.append(pred.detach().cpu())
        else:
            # y: (B,) long
            pred = logits.argmax(dim=1)
            ys_true.append(y.view(-1).detach().cpu())
            ys_pred.append(pred.view(-1).detach().cpu())

    y_true = torch.cat(ys_true, dim=0).numpy()
    y_pred = torch.cat(ys_pred, dim=0).numpy()

    if multilabel:
        # For multilabel, sklearn expects 2D arrays (N,K)
        print(classification_report(y_true, y_pred, target_names=label_names, zero_division=0))
    else:
        print(classification_report(y_true, y_pred, target_names=label_names, zero_division=0))
        # Confusion matrix is only meaningful for multiclass/binary here
        print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))

    return y_true, y_pred
