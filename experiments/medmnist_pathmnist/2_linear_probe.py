from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.base import load_embeddings
from src.models.heads import LinearHead
from src.training.loops import train_one_epoch_classifier, eval_epoch_classifier
from src.utils.utils import set_seed

from experiments.medmnist_pathmnist.config import SEED, DEVICE, OUTDIR


BATCH_SIZE = 4096


def split_path(split: str) -> Path:
    shard_dir = OUTDIR / split
    if shard_dir.is_dir() and (shard_dir / "manifest.json").exists():
        return shard_dir
    return OUTDIR / f"{split}.npz"

def main():
    set_seed(SEED)

    train_path = split_path("train")
    val_path = split_path("val")
    test_path = split_path("test")

    train_ds, y_train, in_dim = load_embeddings(train_path)
    val_ds, _, _ = load_embeddings(val_path)
    test_ds, _, _ = load_embeddings(test_path)

    pin_memory = DEVICE == "cuda"
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=pin_memory)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin_memory)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin_memory)

    n_classes = int(np.max(y_train)) + 1

    head = LinearHead(in_dim, n_classes).to(DEVICE)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)

    for epoch in tqdm(range(1, 6)):
        tr_loss, tr_acc = train_one_epoch_classifier(head, train_loader, optimizer, device=DEVICE)
        va_loss, va_acc = eval_epoch_classifier(head, val_loader, device=DEVICE)
        print(f"epoch {epoch:02d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | val loss {va_loss:.4f} acc {va_acc:.4f}")

    test_loss, test_acc = eval_epoch_classifier(head, test_loader, device=DEVICE)
    print(f"final | test loss: {test_loss:.4f} | test_acc {test_acc:.4f}")

if __name__ == "__main__":
    main()
