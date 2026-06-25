import os
import random
import numpy as np
import torch
import json
from pathlib import Path

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_npz(path, only_x=False):
    path = Path(path)
    if path.is_dir():
        manifest_path = path / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"No manifest.json found in: {path}")

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        X_parts = []
        y_parts = []
        for shard in manifest["shards"]:
            with np.load(path / shard["path"], allow_pickle=False) as d:
                X_parts.append(d["X"])
                if not only_x:
                    y_parts.append(d["y"])

        X = np.concatenate(X_parts, axis=0)
        if only_x:
            return X
        return X, np.concatenate(y_parts, axis=0)

    with np.load(path) as d:
        if "X" in d.files:
            x_key = "X"
        elif "x" in d.files:
            x_key = "x"
        else:
            raise KeyError(f"No X or x array found in: {path}")

        if only_x:
            return d[x_key]
        return d[x_key], d["y"]
    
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

    
def init_output_bias_from_train_prevalence(model, ds_fold, train_idx, device):
    ys = []
    for i in train_idx:
        ys.append(ds_fold[i][1].numpy().astype(np.float32))
    Y = np.stack(ys, axis=0)           # [N, C]
    p = Y.mean(axis=0)                 # prevalence per class
    eps = 1e-6
    p = np.clip(p, eps, 1 - eps)
    bias = np.log(p / (1 - p)).astype(np.float32)  # logit(p)
    with torch.no_grad():
        model.out.bias.copy_(torch.tensor(bias, device=device))



def compute_pos_weight_from_indices(ds, train_idx: np.ndarray, device: str):
    """
    pos_weight[c] = N_neg / N_pos for class c, computed on TRAIN only.
    Targets assumed one-hot (single positive per sample).
    """
    ys = []
    for i in train_idx:
        # ds[i] -> (x, y, lesion_id)
        y = ds[i][1].numpy().astype(np.float32)
        ys.append(y)
    Y = np.stack(ys, axis=0)  # [N, 11]
    pos = Y.sum(axis=0)       # [11]
    neg = Y.shape[0] - pos
    # Avoid div-by-zero; if a class is absent in train, weight 1.0 (or handle differently)
    pos_weight = np.where(pos > 0, neg / pos, 1.0).astype(np.float32)
    return torch.tensor(pos_weight, device=device, dtype=torch.float32)
