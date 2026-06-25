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
