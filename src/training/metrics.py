import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
import numpy as np

@torch.no_grad()
def accuracy_multiclass(logits: torch.Tensor, y: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return (pred == y).float().mean().item()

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
