import torch
import torch.nn.functional as F
import torch.nn as nn
from .metrics import accuracy_multiclass, compute_epoch_metrics_classification

def train_one_epoch_classifier(model, loader, optimizer, loss_function=F.cross_entropy, device="cuda"):
    model.train()
    total_loss = 0.0
    correct = 0
    n = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = loss_function(logits, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(1) == y).sum().item()
        n += bs

    return total_loss / n, correct / n

@torch.no_grad()
def eval_epoch_classifier(model, loader, loss_function=F.cross_entropy, device="cuda"):
    model.eval()
    total_loss, total_acc, n = 0.0, 0.0, 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = loss_function(logits, y)

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc  += accuracy_multiclass(logits, y) * bs
        n += bs

    return total_loss / n, total_acc / n


def run_epoch_classifier(model, loader, optimizer, device, multilabel, train, class_w=None):
    if train and optimizer is None:
        raise ValueError("optimizer must be provided when train=True")

    model.train(train)

    if multilabel:
        criterion = (
            nn.BCEWithLogitsLoss(pos_weight=class_w)
            if class_w is not None
            else nn.BCEWithLogitsLoss()
        )
    else:
        criterion = (
            nn.CrossEntropyLoss(weight=class_w)
            if class_w is not None
            else nn.CrossEntropyLoss()
        )

    total_loss = 0.0
    total_n = 0

    ys_true = []
    ys_pred = []

    for X, y in loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        logits, _ = model(X)

        if multilabel:
            y = y.to(dtype=logits.dtype)
            loss = criterion(logits, y)
            pred = (torch.sigmoid(logits) >= 0.5).to(y.dtype)

            ys_true.append(y.detach().cpu())
            ys_pred.append(pred.detach().cpu())
        else:
            y = y.view(-1).long()
            loss = criterion(logits, y)
            pred = logits.argmax(dim=1)

            ys_true.append(y.detach().cpu())
            ys_pred.append(pred.detach().cpu())

        if train:
            loss.backward()
            optimizer.step()

        bs = X.size(0)
        total_loss += loss.item() * bs
        total_n += bs

    y_true = torch.cat(ys_true, dim=0).numpy()
    y_pred = torch.cat(ys_pred, dim=0).numpy()

    metrics = compute_epoch_metrics_classification(y_true, y_pred, multilabel=multilabel)
    metrics["loss"] = total_loss / max(1, total_n)

    return metrics
