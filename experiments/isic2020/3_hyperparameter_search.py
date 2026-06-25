import gc
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import optuna
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader

from src.data.base import load_embeddings
from src.models.heads import DeepMLPHead
from src.utils.utils import set_seed

from experiments.isic2020.config import DEVICE, OUTDIR, SEED, STUDY_NAME as BASE_STUDY_NAME, TARGET


print("Running on:", DEVICE)

HEAD_TYPE = "deep_mlp"
OPTUNA_SUBDIR = "optuna_deep_mlp"
STUDY_NAME = f"{BASE_STUDY_NAME}_{HEAD_TYPE}"
OUTPUTS_DIR = OUTDIR / OPTUNA_SUBDIR
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

MAX_EPOCHS = int(os.environ.get("ISIC2020_MAX_EPOCHS", "100"))
N_TRIALS = int(os.environ.get("ISIC2020_OPTUNA_TRIALS", "50"))
EARLY_STOPPING_MIN_DELTA = 1e-4

MLP_WIDTHS = [128, 256, 512, 1024]
MLP_DEPTHS = [1, 2, 3, 4]


def split_path(split: str) -> Path:
    shard_dir = OUTDIR / split
    if shard_dir.is_dir() and (shard_dir / "manifest.json").exists():
        return shard_dir
    return OUTDIR / f"{split}.npz"


def load_dataset_metadata() -> dict:
    metadata_path = OUTDIR / "dataset_metadata.json"
    if not metadata_path.exists():
        return {}
    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def flatten_labels(y) -> np.ndarray:
    return np.asarray(y).reshape(-1).astype(np.int64)


def infer_num_classes(*label_arrays, metadata: dict | None = None) -> int:
    class_names = (metadata or {}).get("class_names")
    if class_names:
        return len(class_names)

    max_label = max(int(flatten_labels(labels).max()) for labels in label_arrays)
    return max_label + 1


def class_weight_from_labels(y, n_classes: int, device: str):
    labels = flatten_labels(y)
    counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
    weights = np.ones(n_classes, dtype=np.float32)
    observed = counts > 0
    weights[observed] = counts[observed].sum() / counts[observed]
    weights[observed] /= weights[observed].mean()
    return torch.tensor(weights, dtype=torch.float32, device=device), counts.astype(np.int64)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(range(n_classes)), average="macro", zero_division=0)),
    }
    if n_classes == 2:
        metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
        metrics["selection_metric"] = metrics["balanced_accuracy"]
        metrics["selection_name"] = "balanced_accuracy"
    else:
        metrics["selection_metric"] = metrics["macro_f1"]
        metrics["selection_name"] = "macro_f1"
    return metrics


def make_loss(class_weight, label_smoothing: float):
    def _loss(logits, y):
        return F.cross_entropy(
            logits,
            y,
            weight=class_weight,
            label_smoothing=label_smoothing,
        )

    return _loss


def run_epoch(model, loader, optimizer, loss_fn, *, device: str, n_classes: int, train: bool):
    model.train(train)

    total_loss = 0.0
    total_n = 0
    ys_true = []
    ys_pred = []

    for X, y in loader:
        X = X.to(device, non_blocking=True)
        y = y.view(-1).long().to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            logits = model(X)
            loss = loss_fn(logits, y)

            if train:
                loss.backward()
                optimizer.step()

        pred = logits.argmax(dim=1)
        batch_size = X.size(0)
        total_loss += loss.item() * batch_size
        total_n += batch_size

        ys_true.append(y.detach().cpu())
        ys_pred.append(pred.detach().cpu())

    y_true = torch.cat(ys_true, dim=0).numpy()
    y_pred = torch.cat(ys_pred, dim=0).numpy()
    metrics = compute_metrics(y_true, y_pred, n_classes)
    metrics["loss"] = total_loss / max(1, total_n)
    return metrics


def make_loaders(batch_size: int):
    pin_memory = DEVICE == "cuda"
    train_loader = DataLoader(
        TRAIN_DS,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        VAL_DS,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        TEST_DS,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


def hidden_dims_from_depth_width(depth: int, width: int) -> tuple[int, ...]:
    return (width,) * depth


def make_model(depth: int, width: int, dropout: float):
    hidden_dims = hidden_dims_from_depth_width(depth, width)
    return DeepMLPHead(
        IN_DIM,
        N_CLASSES,
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(DEVICE)


def objective(trial: optuna.Trial):
    set_seed(SEED)

    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-8, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128, 256])
    patience = trial.suggest_categorical("patience", [5, 8, 10, 15])
    use_class_weights = trial.suggest_categorical("use_class_weights", [False, True])
    label_smoothing = trial.suggest_float("label_smoothing", 0.0, 0.1)
    depth = trial.suggest_categorical("depth", MLP_DEPTHS)
    width = trial.suggest_categorical("width", MLP_WIDTHS)
    dropout = trial.suggest_float("dropout", 0.0, 0.6)

    train_loader, val_loader, _ = make_loaders(batch_size)
    class_weight = CLASS_WEIGHT if use_class_weights else None
    loss_fn = make_loss(class_weight, label_smoothing)

    model = make_model(depth, width, dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_metric = -float("inf")
    best_state = None
    best_epoch = 0
    selection_name = "selection_metric"
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = perf_counter()
        tr = run_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            device=DEVICE,
            n_classes=N_CLASSES,
            train=True,
        )
        train_seconds = perf_counter() - epoch_start

        val_start = perf_counter()
        va = run_epoch(
            model,
            val_loader,
            None,
            loss_fn,
            device=DEVICE,
            n_classes=N_CLASSES,
            train=False,
        )
        val_seconds = perf_counter() - val_start
        selection_name = va["selection_name"]
        val_metric = va["selection_metric"]

        trial.report(val_metric, step=epoch)
        if trial.should_prune():
            del model, optimizer, train_loader, val_loader
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise optuna.TrialPruned()

        if val_metric > best_val_metric + EARLY_STOPPING_MIN_DELTA:
            best_val_metric = val_metric
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "epoch": epoch,
                "val_metric": float(val_metric),
                "selection_name": selection_name,
                "trial_number": trial.number,
                "params": dict(trial.params),
                "head_type": HEAD_TYPE,
                "hidden_dims": list(hidden_dims_from_depth_width(depth, width)),
                "n_classes": N_CLASSES,
                "in_dim": IN_DIM,
                "target": TARGET,
                "class_names": CLASS_NAMES,
                "class_counts": CLASS_COUNTS.tolist(),
            }
        else:
            epochs_without_improvement += 1

        msg = (
            f"[trial {trial.number:03d}] epoch {epoch:03d}/{MAX_EPOCHS:03d} | "
            f"train loss {tr['loss']:.4f} acc {tr['accuracy']:.4f} macro_f1 {tr['macro_f1']:.4f} | "
            f"val loss {va['loss']:.4f} acc {va['accuracy']:.4f} macro_f1 {va['macro_f1']:.4f}"
        )
        if "balanced_accuracy" in va:
            msg += f" bal_acc {va['balanced_accuracy']:.4f}"
        msg += (
            f" | time train {train_seconds:.2f}s val {val_seconds:.2f}s | "
            f"patience {epochs_without_improvement}/{patience}"
        )
        print(msg)

        if epochs_without_improvement >= patience:
            print(
                f"[trial {trial.number:03d}] early stopping at epoch {epoch:03d} "
                f"(best {selection_name} {best_val_metric:.4f})"
            )
            break

    if best_state is not None:
        torch.save(best_state, OUTPUTS_DIR / f"trial_{trial.number:04d}_best.pt")
        trial.set_user_attr("best_epoch", best_epoch)
        trial.set_user_attr("selection_name", selection_name)

    del model, optimizer, train_loader, val_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return float(best_val_metric)


def save_checkpoint(study: optuna.Study, trial: optuna.Trial):
    try:
        study.trials_dataframe().to_csv(OUTPUTS_DIR / "optuna_trials.csv", index=False)

        best = study.best_trial
        with open(OUTPUTS_DIR / "optuna_best.txt", "w", encoding="utf-8") as f:
            f.write(f"best_value: {best.value}\n")
            f.write(f"best_trial: {best.number}\n")
            f.write(f"selection_name: {best.user_attrs.get('selection_name')}\n")
            f.write(f"best_epoch: {best.user_attrs.get('best_epoch')}\n")
            for k, v in best.params.items():
                f.write(f"{k}: {v}\n")
    except Exception as e:
        print("[checkpoint] failed:", repr(e))


def evaluate_best_trial(study: optuna.Study):
    best_trial = study.best_trial
    ckpt_path = OUTPUTS_DIR / f"trial_{best_trial.number:04d}_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Best checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=DEVICE)
    depth = int(best_trial.params.get("depth", 2))
    width = int(best_trial.params.get("width", 512))
    hidden_dims = tuple(checkpoint.get("hidden_dims", hidden_dims_from_depth_width(depth, width)))
    dropout = float(best_trial.params.get("dropout", 0.3))

    _, _, test_loader = make_loaders(best_trial.params["batch_size"])

    model = DeepMLPHead(
        IN_DIM,
        N_CLASSES,
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    class_weight = CLASS_WEIGHT if best_trial.params.get("use_class_weights") else None
    loss_fn = make_loss(class_weight, float(best_trial.params.get("label_smoothing", 0.0)))
    te = run_epoch(
        model,
        test_loader,
        None,
        loss_fn,
        device=DEVICE,
        n_classes=N_CLASSES,
        train=False,
    )

    print("\nBest trial test evaluation:")
    print(f"  trial: {best_trial.number}")
    print(f"  selected_by: {checkpoint.get('selection_name', best_trial.user_attrs.get('selection_name'))}")
    print(f"  val_metric: {best_trial.value:.4f}")
    print(f"  test_loss: {te['loss']:.4f}")
    print(f"  test_accuracy: {te['accuracy']:.4f}")
    print(f"  test_macro_f1: {te['macro_f1']:.4f}")
    if "balanced_accuracy" in te:
        print(f"  test_balanced_accuracy: {te['balanced_accuracy']:.4f}")

    y_true, y_pred = collect_predictions(model, test_loader)
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(N_CLASSES)),
        target_names=CLASS_NAMES,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))
    print("\nClassification report:")
    print(report)
    print("Confusion matrix:")
    print(cm)

    with open(OUTPUTS_DIR / "final_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "trial": best_trial.number,
                "val_metric": best_trial.value,
                "selection_name": checkpoint.get("selection_name", best_trial.user_attrs.get("selection_name")),
                "head_type": checkpoint.get("head_type", HEAD_TYPE),
                "hidden_dims": list(hidden_dims),
                "test": te,
                "params": best_trial.params,
                "class_names": CLASS_NAMES,
            },
            f,
            indent=2,
        )

    with open(OUTPUTS_DIR / "final_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
        f.write("\nConfusion matrix:\n")
        f.write(np.array2string(cm))
        f.write("\n")

    return te


@torch.no_grad()
def collect_predictions(model, loader):
    model.eval()
    ys_true = []
    ys_pred = []
    for X, y in loader:
        X = X.to(DEVICE, non_blocking=True)
        y = y.view(-1).long().to(DEVICE, non_blocking=True)
        logits = model(X)
        ys_true.append(y.detach().cpu())
        ys_pred.append(logits.argmax(dim=1).detach().cpu())
    return torch.cat(ys_true).numpy(), torch.cat(ys_pred).numpy()


METADATA = load_dataset_metadata()
CLASS_NAMES = METADATA.get("class_names")

TRAIN_PATH = split_path("train")
VAL_PATH = split_path("val")
TEST_PATH = split_path("test")

TRAIN_DS, Y_TRAIN, IN_DIM = load_embeddings(TRAIN_PATH)
VAL_DS, Y_VAL, _ = load_embeddings(VAL_PATH)
TEST_DS, Y_TEST, _ = load_embeddings(TEST_PATH)

N_CLASSES = infer_num_classes(Y_TRAIN, Y_VAL, Y_TEST, metadata=METADATA)
if CLASS_NAMES is None:
    CLASS_NAMES = [str(index) for index in range(N_CLASSES)]

CLASS_WEIGHT, CLASS_COUNTS = class_weight_from_labels(Y_TRAIN, N_CLASSES, DEVICE)

print(f"Embeddings: in_dim={IN_DIM}, n_classes={N_CLASSES}, target={TARGET!r}, head={HEAD_TYPE}")
print(f"Class counts: {CLASS_COUNTS.tolist()}")


def main():
    set_seed(SEED)

    storage_url = f"sqlite:///{(OUTPUTS_DIR / 'optuna_study.db').as_posix()}"

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=5,
            interval_steps=1,
        ),
        storage=storage_url,
        study_name=STUDY_NAME,
        load_if_exists=True,
    )

    study.optimize(
        objective,
        n_trials=N_TRIALS,
        gc_after_trial=True,
        callbacks=[save_checkpoint],
        catch=(RuntimeError, OSError, ValueError),
    )

    print("\nBest trial:")
    print("  value:", study.best_trial.value)
    print("  params:")
    for k, v in study.best_trial.params.items():
        print(f"    {k}: {v}")
    print("  best_epoch:", study.best_trial.user_attrs.get("best_epoch"))
    print("  selection_name:", study.best_trial.user_attrs.get("selection_name"))

    study.trials_dataframe().to_csv(OUTPUTS_DIR / "optuna_trials.csv", index=False)
    evaluate_best_trial(study)


if __name__ == "__main__":
    main()
