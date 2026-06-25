import argparse
from functools import partial
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import ray
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from experiments.MILK10k.config import DATA_ROOT, DEVICE, OUTDIR, SEED
from src.data.milk10k import MILK10kEmbeddingDatasetFast, ImputeAndStandardizeMetaWrapper
from src.models.heads import Milk10kHead
from src.training.loops import train_one_epoch_multilabel, eval_one_epoch_multilabel
from src.training.metrics import SoftDiceLoss
from src.utils.utils import init_output_bias_from_train_prevalence, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Run MILK10k Optuna search with Ray.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--embedding-dir", type=Path, default=OUTDIR)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--storage-url", type=str, default=None)
    parser.add_argument("--study-name", type=str, default="milk10k_hiera_probe")
    parser.add_argument("--n-trials", type=int, default=100)
    parser.add_argument("--device", type=str, default=DEVICE)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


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


def objective(trial: optuna.Trial, data_root: Path, embedding_dir: Path, device: str, smoke_test: bool):
    set_seed(SEED)

    df_images = pd.read_csv(str(data_root.joinpath("MILK10k_Training_Metadata.csv")))
    df_labels = pd.read_csv(str(data_root.joinpath("MILK10k_Training_GroundTruth.csv")))
    ds = MILK10kEmbeddingDatasetFast(df_images, df_labels, embedding_dir, cache_embeddings=False, preload_embeddings=True)

    idx_all = np.arange(len(ds))
    y_strat = ds.y.argmax(axis=1).astype(np.int64)

    if smoke_test:
        image_hidden_dim = trial.suggest_categorical("image_hidden_dim", [64])
        metadata_hidden_dim = trial.suggest_categorical("metadata_hidden_dim", [8])
        fusion_hidden_dim = trial.suggest_categorical("fusion_hidden_dim", [64])
        dropout = 0.1
        lr = 1e-4
        weight_decay = 1e-5
        dice_w = 0.0
        sampler_alpha = 0.0
        batch_size = trial.suggest_categorical("batch_size", [32])
        epochs = trial.suggest_categorical("epochs", [1])
        patience = trial.suggest_categorical("patience", [1])
        n_splits = trial.suggest_categorical("cv_folds", [2])
    else:
        image_hidden_dim = trial.suggest_categorical("image_hidden_dim", [64, 96, 128, 192, 256])
        metadata_hidden_dim = trial.suggest_categorical("metadata_hidden_dim", [8, 16, 32, 64])
        fusion_hidden_dim = trial.suggest_categorical("fusion_hidden_dim", [64, 96, 128, 192, 256])
        dropout = trial.suggest_float("dropout", 0.1, 0.6)
        lr = trial.suggest_float("lr", 1e-4, 1e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 5e-3, log=True)
        dice_w = trial.suggest_float("dice_w", 0.0, 0.6)
        sampler_alpha = trial.suggest_float("sampler_alpha", 0.0, 1.0)
        batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
        epochs = trial.suggest_categorical("epochs", [40, 60, 80, 100])
        patience = trial.suggest_categorical("patience", [7, 10, 15])
        n_splits = trial.suggest_categorical("cv_folds", [2, 3])

    head_cfg = dict(
        image_hidden_dim=image_hidden_dim,
        metadata_hidden_dim=metadata_hidden_dim,
        fusion_hidden_dim=fusion_hidden_dim,
        dropout=dropout,
        image_dim=768,
        image_metadata_dim=7,
        metadata_dim=4,
        n_images=2,
        n_classes=11,
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    fold_f1s = []
    min_delta = 1e-4
    num_workers = 0

    for fold_id, (train_idx, val_idx) in enumerate(skf.split(idx_all, y_strat), start=1):
        ds_fold = ImputeAndStandardizeMetaWrapper(ds, train_idx=train_idx)
        train_loader, val_loader = make_loaders(
            ds_fold,
            train_idx,
            val_idx,
            batch_size=batch_size,
            num_workers=num_workers,
            sampler_alpha=sampler_alpha,
        )

        model = Milk10kHead(**head_cfg).to(device)
        init_output_bias_from_train_prevalence(model, ds_fold, train_idx, device)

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
            train_one_epoch_multilabel(
                model, train_loader, optimizer, loss_fn=loss_fn, device=device
            )
            _, va_f1, _ = eval_one_epoch_multilabel(
                model, val_loader, loss_fn=loss_fn, device=device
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


def save_checkpoint(study: optuna.Study, trial: optuna.Trial, output_dir: Path):
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        study.trials_dataframe().to_csv(output_dir / "optuna_milk10k_trials.csv", index=False)
        best = study.best_trial
        with open(output_dir / "optuna_milk10k_best.txt", "w") as f:
            f.write(f"best_value: {best.value}\n")
            for key, value in best.params.items():
                f.write(f"{key}: {value}\n")
    except Exception as exc:
        print("[checkpoint] failed:", repr(exc))


@ray.remote(num_gpus=1)
def run_search(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    storage_url = args.storage_url or f"sqlite:///{args.output_dir / 'optuna_milk10k.db'}"

    sampler = optuna.samplers.TPESampler(seed=SEED)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=20)

    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        storage=storage_url,
        study_name=args.study_name,
        load_if_exists=True,
    )

    study.optimize(
        partial(
            objective,
            data_root=args.data_root,
            embedding_dir=args.embedding_dir,
            device=args.device,
            smoke_test=args.smoke_test,
        ),
        n_trials=1 if args.smoke_test else args.n_trials,
        gc_after_trial=True,
        callbacks=[partial(save_checkpoint, output_dir=args.output_dir)],
        catch=(RuntimeError, OSError, ValueError),
    )

    print("\nBest trial:")
    print("  value:", study.best_trial.value)
    print("  params:")
    for key, value in study.best_trial.params.items():
        print(f"    {key}: {value}")

    study.trials_dataframe().to_csv(args.output_dir / "optuna_milk10k_trials.csv", index=False)


def main():
    args = parse_args()
    ray.init(address="auto")
    ray.get(run_search.remote(args))


if __name__ == "__main__":
    main()
