import os
import random
import numpy as np
import torch

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_npz(path, only_x=False):
    d = np.load(path)
    if only_x:
        return d["X"]
    else:
        return d["X"], d["y"]
    
def build_loss_weight(train_ds, device):
    """
    Returns:
      - multiclass: class_w tensor of shape (C,)
      - multilabel: pos_weight tensor of shape (K,)
    """
    if train_ds.task == "multiclass":
        counts = torch.tensor(train_ds.class_counts, dtype=torch.float32, device=device)
        class_w = counts.sum() / counts.clamp_min(1.0)
        class_w = class_w / class_w.mean()
        return class_w

    if train_ds.task == "multilabel":
        pos = torch.tensor(train_ds.class_counts, dtype=torch.float32, device=device)
        neg = float(len(train_ds)) - pos
        pos_weight = neg / pos.clamp_min(1.0)
        return pos_weight

    raise ValueError(f"Unsupported task: {train_ds.task}")
