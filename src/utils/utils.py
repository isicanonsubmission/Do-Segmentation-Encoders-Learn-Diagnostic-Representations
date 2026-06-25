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