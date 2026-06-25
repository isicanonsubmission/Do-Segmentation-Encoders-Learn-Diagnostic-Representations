import torch
import torch.nn as nn
import torch.nn.functional as F
from .metrics import accuracy_multiclass, macro_f1_at_threshold, macro_f1_at_threshold_from_tensors

def train_one_epoch_classifier(model, loader, optimizer, loss_function=F.cross_entropy, device="cuda"):
    model.train()
    total_loss = 0.0
    correct = 0
    n = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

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
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = loss_function(logits, y)

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc  += accuracy_multiclass(logits, y) * bs
        n += bs

    return total_loss / n, total_acc / n


# MILK10k 

def train_one_epoch_multilabel(
    model,
    loader,
    optimizer,
    loss_fn: nn.Module,
    device="cuda",
    thr: float = 0.5,
):
    model.train()
    total_loss, n = 0.0, 0
    all_logits = []
    all_targets = []

    for batch in loader:
        if len(batch) == 3:
            x, y, _ = batch
        else:
            x, y = batch

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).float()

        logits = model(x)  # [B, C]
        loss = loss_fn(logits, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        n += bs

        # collect for epoch-level macro F1
        all_logits.append(logits.detach())
        all_targets.append(y.detach())

    logits_cat = torch.cat(all_logits, dim=0)
    targets_cat = torch.cat(all_targets, dim=0)

    macro_f1, _ = macro_f1_at_threshold_from_tensors(logits_cat, targets_cat, thr=thr)

    return total_loss / n, macro_f1

@torch.no_grad()
def eval_one_epoch_multilabel(model, loader, loss_fn, device="cuda"):
    model.eval()
    total_loss, n = 0.0, 0
    all_logits, all_targets = [], []

    for batch in loader:
        if len(batch) == 3:
            x, y, _ = batch
        else:
            x, y = batch

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).float()

        logits = model(x)
        loss = loss_fn(logits, y)

        bs = x.size(0)
        total_loss += loss.item() * bs
        n += bs

        all_logits.append(logits.detach())
        all_targets.append(y.detach())

    logits_cat = torch.cat(all_logits, dim=0)
    targets_cat = torch.cat(all_targets, dim=0)

    macro_f1, per_class_f1, _ = macro_f1_at_threshold(logits_cat, targets_cat, thr=0.5)
    return total_loss / n, macro_f1, per_class_f1