import torch
import torch.nn as nn
import torch.nn.functional as F
from .metrics import accuracy_multiclass


def _unpack_batch(batch):
    if len(batch) < 2:
        raise ValueError("Expected a batch with at least x and y")
    return batch[0], batch[1]


def _as_logits(model_output):
    if isinstance(model_output, (tuple, list)):
        return model_output[0]
    return model_output


@torch.no_grad()
def _multilabel_f1_counts(logits, targets, threshold=0.5):
    probs = torch.sigmoid(logits)
    pred = (probs >= threshold).to(targets.dtype)
    tp = (pred * targets).sum(dim=0)
    fp = (pred * (1 - targets)).sum(dim=0)
    fn = ((1 - pred) * targets).sum(dim=0)
    return tp, fp, fn


def _f1_from_counts(tp, fp, fn, eps=1e-9):
    per_class_f1 = (2 * tp) / (2 * tp + fp + fn + eps)
    return per_class_f1.mean().item(), per_class_f1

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


def train_one_epoch_multilabel(model, loader, optimizer, loss_fn, device="cuda", threshold=0.5):
    model.train()
    total_loss = 0.0
    n = 0
    tp = fp = fn = None

    for batch in loader:
        x, y = _unpack_batch(batch)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).float()

        logits = _as_logits(model(x))
        loss = loss_fn(logits, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        n += bs

        batch_tp, batch_fp, batch_fn = _multilabel_f1_counts(logits.detach(), y.detach(), threshold)
        if tp is None:
            tp, fp, fn = batch_tp, batch_fp, batch_fn
        else:
            tp += batch_tp
            fp += batch_fp
            fn += batch_fn

    macro_f1, _ = _f1_from_counts(tp, fp, fn)
    return total_loss / n, macro_f1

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


@torch.no_grad()
def eval_one_epoch_multilabel(model, loader, loss_fn, device="cuda", threshold=0.5):
    model.eval()
    total_loss = 0.0
    n = 0
    tp = fp = fn = None

    for batch in loader:
        x, y = _unpack_batch(batch)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).float()

        logits = _as_logits(model(x))
        loss = loss_fn(logits, y)

        bs = x.size(0)
        total_loss += loss.item() * bs
        n += bs

        batch_tp, batch_fp, batch_fn = _multilabel_f1_counts(logits, y, threshold)
        if tp is None:
            tp, fp, fn = batch_tp, batch_fp, batch_fn
        else:
            tp += batch_tp
            fp += batch_fp
            fn += batch_fn

    macro_f1, per_class_f1 = _f1_from_counts(tp, fp, fn)
    return total_loss / n, macro_f1, per_class_f1
