from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from time import perf_counter

from src.training.loops import run_epoch_classifier
from src.training.metrics import classification_report_after_run
from src.utils.utils import set_seed, build_loss_weight
from src.models.heads import WeightedSumClassifier
from src.data.base import load_3d_embeddings

from experiments.MedMNIST3D.config import SEED, DEVICE, EMBEDDINGS_ROOT, DATASETS

from medmnist import INFO


epochs=20
batch_size=512
lr=3e-4
device=DEVICE
use_class_weights=True
num_workers = 0
dropout=0.6
hidden = 16
weight_decay = 1e-4

def main():
    set_seed(SEED)

    for dataset in tqdm(DATASETS):
        outdir_dataset = EMBEDDINGS_ROOT / dataset

        train_ds = load_3d_embeddings(outdir_dataset / "train")
        val_ds = load_3d_embeddings(outdir_dataset / "val", num_outputs=train_ds.num_outputs)
        test_ds = load_3d_embeddings(outdir_dataset / "test", num_outputs=train_ds.num_outputs)

        assert train_ds.num_slices == val_ds.num_slices == test_ds.num_slices, "Depth mismatch across splits"
        assert train_ds.embed_dim == val_ds.embed_dim == test_ds.embed_dim, "Embed dim mismatch across splits"
        assert train_ds.task == val_ds.task == test_ds.task, "Task mismatch across splits"

        multilabel = train_ds.is_multilabel
        num_outputs = train_ds.num_outputs
        embed_dim = train_ds.embed_dim

        class_w = build_loss_weight(train_ds, device) if use_class_weights else None

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(device == "cuda"),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device == "cuda"),
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device == "cuda"),
        )

        model = WeightedSumClassifier(
            embed_dim=embed_dim,
            num_outputs=num_outputs,
            hidden=hidden,
            dropout=dropout,
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        best_state = None
        best_val_selection_metric = -float("inf")
        best_val_loss = float("inf")
        selection_name = None

        for ep in range(1, epochs + 1):
            train_start = perf_counter()
            tr = run_epoch_classifier(model, train_loader, optimizer, device, multilabel, train=True, class_w=class_w)
            train_seconds = perf_counter() - train_start
            val_start = perf_counter()
            va = run_epoch_classifier(model, val_loader, None, device, multilabel, train=False, class_w=class_w)
            val_seconds = perf_counter() - val_start

            if selection_name is None:
                selection_name = va["selection_name"]

            msg = (
                f"[{ep:03d}/{epochs:03d}] "
                f"train loss={tr['loss']:.4f} acc={tr['accuracy']:.4f} macro_f1={tr['macro_f1']:.4f} | "
                f"val loss={va['loss']:.4f} acc={va['accuracy']:.4f} macro_f1={va['macro_f1']:.4f} | "
                f"time train {train_seconds:.2f}s val {val_seconds:.2f}s"
            )
            if "balanced_accuracy" in tr:
                msg += f" bal_acc={tr['balanced_accuracy']:.4f}"
            if "balanced_accuracy" in va:
                msg += f" val_bal_acc={va['balanced_accuracy']:.4f}"

            print(msg)

            if va["selection_metric"] > best_val_selection_metric:
                best_val_selection_metric = va["selection_metric"]
                best_val_loss = va["loss"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)

        te = run_epoch_classifier(model, test_loader, None, device, multilabel, train=False, class_w=class_w)

        msg = (
            f"TEST: loss={te['loss']:.4f} "
            f"acc={te['accuracy']:.4f} "
            f"macro_f1={te['macro_f1']:.4f}"
        )
        if "balanced_accuracy" in te:
            msg += f" bal_acc={te['balanced_accuracy']:.4f}"
        print(msg)

        stats = {
            "test": te,
            "best_val_loss": best_val_loss,
            "best_val_selection_metric": best_val_selection_metric,
            "selection_name": selection_name,
            "multilabel": multilabel,
            "num_slices": train_ds.num_slices,
            "embed_dim": train_ds.embed_dim,
            "num_outputs": train_ds.num_outputs,
            "class_counts": train_ds.class_counts,
        }

        print(
            f"{dataset}: selected by {stats['selection_name']}="
            f"{stats['best_val_selection_metric']:.4f}"
        )

        label_names = None
        if not stats["multilabel"]:
            label_names = [
                INFO[dataset]["label"][str(i)]
                for i in range(stats["num_outputs"])
            ]

        classification_report_after_run(
            model=model,
            loader=test_loader,
            device=DEVICE,
            multilabel=stats["multilabel"],
            label_names=label_names,
        )

if __name__ == "__main__":
    main()
