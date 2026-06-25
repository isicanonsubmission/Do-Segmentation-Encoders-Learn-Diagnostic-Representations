from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.base import EmbeddingDataset
from src.models.heads import LinearHead
from src.training.loops import train_one_epoch_classifier, eval_epoch_classifier
from src.utils.utils import set_seed, load_npz

from experiments.medmnist_pathmnist.config import SEED, DEVICE, OUTDIR

def main():
    set_seed(SEED)

    X_train, y_train = load_npz(OUTDIR / "train.npz")
    X_val, y_val     = load_npz(OUTDIR / "val.npz")
    X_test, y_test   = load_npz(OUTDIR / "test.npz")

    train_ds = EmbeddingDataset(X_train, y_train)
    val_ds   = EmbeddingDataset(X_val, y_val)
    test_ds  = EmbeddingDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=64, shuffle=False, num_workers=4, pin_memory=False)
    test_loader  = DataLoader(test_ds,  batch_size=64, shuffle=False, num_workers=4, pin_memory=False)

    in_dim = X_train.shape[1]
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