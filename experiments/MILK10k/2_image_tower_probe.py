import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import WeightedRandomSampler, DataLoader, Subset
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.data.milk10k import MILK10kEmbeddingDatasetFast, ImputeAndStandardizeMetaWrapper
from src.models.heads import Milk10kHead
from src.training.loops import train_one_epoch_multilabel, eval_one_epoch_multilabel
from src.training.metrics import SoftDiceLoss
from src.utils.utils import set_seed, init_output_bias_from_train_prevalence, compute_pos_weight_from_indices

from experiments.MILK10k.config import SEED, DEVICE, OUTDIR, DATA_ROOT, EMBEDDING_DIM

def main():
    set_seed(SEED)

    df_images = pd.read_csv(str(DATA_ROOT.joinpath("MILK10k_Training_Metadata.csv")))
    df_labels = pd.read_csv(str(DATA_ROOT.joinpath("MILK10k_Training_GroundTruth.csv")))
    # ds = MILK10kEmbeddingDataset(df_images, df_labels, OUTDIR)
    ds = MILK10kEmbeddingDatasetFast(
        df_images,
        df_labels,
        OUTDIR,
        embedding_dim=EMBEDDING_DIM,
        cache_embeddings=False,
        preload_embeddings=True,
    )

    patience = 15
    min_delta = 1e-4 

    # ---- hyperparams for the head + training ----
    head_cfg = dict(
        image_hidden_dim=192,
        metadata_hidden_dim=64,
        fusion_hidden_dim=96,
        dropout=0.5,
        image_dim=EMBEDDING_DIM,
        image_metadata_dim=7,
        metadata_dim=4,
        n_images=2,
        n_classes=11,
    )

    batch_size = 32
    num_workers = 0
    lr = 2e-4
    weight_decay = 1e-4
    epochs = 60
    dice_w = 0.44
    sampler_alpha = 0.31  # 0.0 -> uniform sampling, 1.0 -> full inverse-frequency

    fold_results = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    idx_all = np.arange(len(ds))
    y_strat = ds.y.argmax(axis=1).astype(np.int64)

    for fold_id, (train_idx, val_idx) in enumerate(skf.split(idx_all, y_strat), start=1):

        print(f"\n==== Fold {fold_id}/5 ====")
        print(f"train n={len(train_idx)} | val n={len(val_idx)}")
        ds_fold = ImputeAndStandardizeMetaWrapper(ds, train_idx=train_idx)


        def class_support(ds_fold, idx):
            Y = ds_fold.ds.y[idx]  # [N, C] numpy
            pos = Y.sum(axis=0).astype(int)
            return pos

        train_pos = class_support(ds_fold, train_idx)
        val_pos   = class_support(ds_fold, val_idx)
        print("train positives per class:", train_pos.tolist())
        print("val positives per class:  ", val_pos.tolist())

        y_train = ds_fold.ds.y[train_idx].argmax(axis=1)  # ds_fold.ds is the base fast dataset
        class_counts = np.bincount(y_train, minlength=ds_fold.ds.y.shape[1]).astype(np.float32)
        class_weights = (1.0 / np.maximum(class_counts, 1.0)) ** sampler_alpha
        sample_weights = class_weights[y_train]
        sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_idx),
            replacement=True,
        )

        train_loader = DataLoader(
            Subset(ds_fold, train_idx),
            batch_size=batch_size,
            sampler=sampler,
            shuffle=False,          # MUST be False with sampler
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
        )

        val_loader = DataLoader(
            Subset(ds_fold, val_idx),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
        )
        
        model = Milk10kHead(**head_cfg).to(DEVICE)
        init_output_bias_from_train_prevalence(model, ds_fold, train_idx, DEVICE)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        bce = nn.BCEWithLogitsLoss()
        dice = SoftDiceLoss()

        
        def loss_fn(logits, y):
            return (1-dice_w)* bce(logits, y) + dice_w * dice(logits, y)

        best_val_f1 = -float("inf")
        best_metrics = None
        best_state = None
        best_va_per_class_f1 = None  # keep per-class F1 of best epoch
        
        epochs_without_improvement = 0

        for epoch in range(1, epochs + 1):
            tr_loss, tr_f1 = train_one_epoch_multilabel(
                model, train_loader, optimizer, loss_fn=loss_fn, device=DEVICE
            )
            va_loss, va_f1, va_per_class_f1 = eval_one_epoch_multilabel(
                model, val_loader, loss_fn=loss_fn, device=DEVICE
            )
            scheduler.step()
            # concise epoch log
            print(
                f"epoch {epoch:02d} | "
                f"train loss {tr_loss:.4f} macroF1@0.5 {tr_f1:.4f} | "
                f"val loss {va_loss:.4f} macroF1@0.5 {va_f1:.4f}"
            )

            # select best by primary metric (macro F1), tie-break by lower loss
            improvement = (va_f1 > best_val_f1 + min_delta) or (
                abs(va_f1 - best_val_f1) <= min_delta
                and best_metrics is not None
                and va_loss < best_metrics["val_loss"]
            )
            if improvement:
                best_val_f1 = va_f1
                best_metrics = {
                    "epoch": epoch,
                    "val_loss": float(va_loss),
                    "val_macro_f1": float(va_f1),
                }
                best_va_per_class_f1 = va_per_class_f1.detach().cpu().float().numpy()
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement>=patience:
                    print(f"Early stopping at epoch {epoch} (no val_macro_f1 improvement for {patience} epochs)")
                    break
        # restore best
        if best_state is not None:
            model.load_state_dict(best_state)

        print(f"Best fold {fold_id}: {best_metrics}")
        fold_results.append(best_metrics)

        # (optional) show worst/best classes for the best epoch of the fold
        if best_va_per_class_f1 is not None:
            # print top/bottom 3 classes by F1 without spamming
            order = np.argsort(best_va_per_class_f1)
            low = order[:3]
            high = order[-3:][::-1]
            print("  lowest per-class F1:", [(int(i), float(best_va_per_class_f1[i])) for i in low])
            print("  highest per-class F1:", [(int(i), float(best_va_per_class_f1[i])) for i in high])

        # free VRAM between folds
        del model
        torch.cuda.empty_cache()
    # ---- summarize ----
    val_losses = np.array([r["val_loss"] for r in fold_results], dtype=float)
    val_macro_f1 = np.array([r["val_macro_f1"] for r in fold_results], dtype=float)
    best_epochs = np.array([r["epoch"] for r in fold_results], dtype=int)

    print("\n==== 5-fold CV summary (best epoch per fold) ====")
    print(f"val_macro_f1@0.5 mean={val_macro_f1.mean():.4f} std={val_macro_f1.std(ddof=1):.4f}")
    print(f"val_loss         mean={val_losses.mean():.4f} std={val_losses.std(ddof=1):.4f}")
    print(f"best_epoch       mean={best_epochs.mean():.2f} std={best_epochs.std(ddof=1):.2f}")


if __name__ == "__main__":
    main()
