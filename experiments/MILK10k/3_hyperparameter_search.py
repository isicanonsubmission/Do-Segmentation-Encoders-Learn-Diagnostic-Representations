import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold

import optuna

from src.data.milk10k import MILK10kEmbeddingDatasetFast, ImputeAndStandardizeMetaWrapper
from src.models.heads import Milk10kHead
from src.training.loops import train_one_epoch_multilabel, eval_one_epoch_multilabel
from src.training.metrics import SoftDiceLoss
from src.utils.utils import set_seed, init_output_bias_from_train_prevalence
from experiments.MILK10k.config import (
    SEED,
    DEVICE,
    OUTDIR,
    DATA_ROOT,
    EMBEDDING_DIM,
    STUDY_NAME,
    OPTUNA_STORAGE,
    OPTUNA_TRIALS_CSV,
    OPTUNA_BEST_TXT,
)


# -------------------------
# Utility: build loaders
# -------------------------
def make_loaders(ds_fold, train_idx, val_idx, batch_size, num_workers, sampler_alpha: float):
    y_train = ds_fold.ds.y[train_idx].argmax(axis=1)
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
        shuffle=False,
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
    return train_loader, val_loader


def objective(trial: optuna.Trial):
    set_seed(SEED)

    # Load dataset once per trial
    df_images = pd.read_csv(str(DATA_ROOT.joinpath("MILK10k_Training_Metadata.csv")))
    df_labels = pd.read_csv(str(DATA_ROOT.joinpath("MILK10k_Training_GroundTruth.csv")))
    ds = MILK10kEmbeddingDatasetFast(
        df_images,
        df_labels,
        OUTDIR,
        embedding_dim=EMBEDDING_DIM,
        cache_embeddings=False,
        preload_embeddings=True,
    )

    idx_all = np.arange(len(ds))
    y_strat = ds.y.argmax(axis=1).astype(np.int64)

    # ---- Hyperparameters to tune ----
    image_hidden_dim = trial.suggest_categorical("image_hidden_dim", [64, 96, 128, 192, 256])
    metadata_hidden_dim = trial.suggest_categorical("metadata_hidden_dim", [8, 16, 32, 64])
    fusion_hidden_dim = trial.suggest_categorical("fusion_hidden_dim", [64, 96, 128, 192, 256])
    dropout = trial.suggest_float("dropout", 0.1, 0.6)

    lr = trial.suggest_float("lr", 1e-4, 1e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 5e-3, log=True)

    dice_w = trial.suggest_float("dice_w", 0.0, 0.6)
    sampler_alpha = trial.suggest_float("sampler_alpha", 0.0, 1.0)

    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])

    num_workers = 0

    epochs = trial.suggest_categorical("epochs", [40, 60, 80, 100])
    patience = trial.suggest_categorical("patience", [7, 10, 15])
    min_delta = 1e-4

    head_cfg = dict(
        image_hidden_dim=image_hidden_dim,
        metadata_hidden_dim=metadata_hidden_dim,
        fusion_hidden_dim=fusion_hidden_dim,
        dropout=dropout,
        image_dim=EMBEDDING_DIM,
        image_metadata_dim=7,
        metadata_dim=4,
        n_images=2,
        n_classes=11,
    )

    n_splits = trial.suggest_categorical("cv_folds", [2, 3])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    fold_f1s = []

    for fold_id, (train_idx, val_idx) in enumerate(skf.split(idx_all, y_strat), start=1):
        ds_fold = ImputeAndStandardizeMetaWrapper(ds, train_idx=train_idx)
        train_loader, val_loader = make_loaders(
            ds_fold, train_idx, val_idx,
            batch_size=batch_size,
            num_workers=num_workers,
            sampler_alpha=sampler_alpha
        )

        model = Milk10kHead(**head_cfg).to(DEVICE)
        init_output_bias_from_train_prevalence(model, ds_fold, train_idx, DEVICE)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        dice = SoftDiceLoss()
        bce = nn.BCEWithLogitsLoss()

        def loss_fn(logits, y):
            if dice_w <= 0:
                return bce(logits, y)
            return (1.0 - dice_w) * bce(logits, y) + dice_w * dice(logits, y)

        best_val_f1 = -float("inf")
        epochs_wo = 0

        for epoch in range(1, epochs + 1):
            tr_loss, tr_f1 = train_one_epoch_multilabel(
                model, train_loader, optimizer, loss_fn=loss_fn, device=DEVICE
            )
            va_loss, va_f1, _ = eval_one_epoch_multilabel(
                model, val_loader, loss_fn=loss_fn, device=DEVICE
            )
            scheduler.step()

            trial.report(va_f1, step=(fold_id - 1) * epochs + epoch)
            if trial.should_prune():
                del model
                torch.cuda.empty_cache()
                raise optuna.TrialPruned()

            if va_f1 > best_val_f1 + min_delta:
                best_val_f1 = va_f1
                epochs_wo = 0
            else:
                epochs_wo += 1
                if epochs_wo >= patience:
                    break

        fold_f1s.append(best_val_f1)

        del model
        torch.cuda.empty_cache()

    return float(np.mean(fold_f1s))


def save_checkpoint(study: optuna.Study, trial: optuna.Trial):
    """
    Callback executed after each trial to persist a CSV snapshot.
    Study itself is already persisted via SQLite storage.
    """
    try:
        df = study.trials_dataframe()
        OPTUNA_TRIALS_CSV.parent.mkdir(parents=True, exist_ok=True)
        OPTUNA_BEST_TXT.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(OPTUNA_TRIALS_CSV, index=False)
        # also save best-so-far
        best = study.best_trial
        with open(OPTUNA_BEST_TXT, "w") as f:
            f.write(f"best_value: {best.value}\n")
            for k, v in best.params.items():
                f.write(f"{k}: {v}\n")
    except Exception as e:
        # don't crash the optimization because of checkpointing
        print("[checkpoint] failed:", repr(e))


def main():
    # Persistent storage (crash-proof)
    OPTUNA_TRIALS_CSV.parent.mkdir(parents=True, exist_ok=True)
    storage_url = OPTUNA_STORAGE
    study_name = STUDY_NAME

    sampler = optuna.samplers.TPESampler(seed=SEED)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=20)

    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        storage=storage_url,
        study_name=study_name,
        load_if_exists=True,   # <-- resume automatically
    )

    # Keep the run from dying on random errors (optional but helpful)
    # You can add more exception types if you hit them often.
    study.optimize(
        objective,
        n_trials=100,
        gc_after_trial=True,
        callbacks=[save_checkpoint],
        catch=(RuntimeError, OSError, ValueError),
    )

    print("\nBest trial:")
    print("  value:", study.best_trial.value)
    print("  params:")
    for k, v in study.best_trial.params.items():
        print(f"    {k}: {v}")

    # Final save
    study.trials_dataframe().to_csv(OPTUNA_TRIALS_CSV, index=False)


if __name__ == "__main__":
    main()
