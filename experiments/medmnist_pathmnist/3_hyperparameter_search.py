from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import optuna

from src.data.base import EmbeddingDataset
from src.models.heads import LinearHead
from src.training.loops import train_one_epoch_classifier, eval_epoch_classifier
from src.utils.utils import set_seed, load_npz

from experiments.medmnist_pathmnist.config import SEED, DEVICE, OUTDIR


OUTPUTS_DIR = OUTDIR / "optuna"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

FIXED_BATCH_SIZE = 64
MAX_EPOCHS = 100
EARLY_STOPPING_MIN_DELTA = 1e-3

X_train, y_train = load_npz(OUTDIR / "train.npz")
X_val, y_val     = load_npz(OUTDIR / "val.npz")
X_test, y_test   = load_npz(OUTDIR / "test.npz")

TRAIN_DS = EmbeddingDataset(X_train, y_train)
VAL_DS   = EmbeddingDataset(X_val, y_val)
TEST_DS  = EmbeddingDataset(X_test, y_test)

IN_DIM = X_train.shape[1]
N_CLASSES = int(np.max(y_train)) + 1

def make_loaders(batch_size: int):
    train_loader = DataLoader(
        TRAIN_DS,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE == "cuda"),
    )
    val_loader = DataLoader(
        VAL_DS,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE == "cuda"),
    )
    test_loader = DataLoader(
        TEST_DS,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE == "cuda"),
    )
    return train_loader, val_loader, test_loader

def objective(trial: optuna.Trial):
    set_seed(SEED)

    # ---- hyperparameters ----
    lr = trial.suggest_float("lr", 1e-5, 5e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    patience = trial.suggest_categorical("patience", [3, 5, 8, 10])

    train_loader, val_loader, _ = make_loaders(
        batch_size=FIXED_BATCH_SIZE,
    )

    model = LinearHead(IN_DIM, N_CLASSES).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_acc = -float("inf")
    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch_classifier(
            model, train_loader, optimizer, device=DEVICE
        )
        va_loss, va_acc = eval_epoch_classifier(
            model, val_loader, device=DEVICE
        )

        # report intermediate result for pruning
        trial.report(va_acc, step=epoch)
        if trial.should_prune():
            del model
            torch.cuda.empty_cache()
            raise optuna.TrialPruned()

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = {
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "epoch": epoch,
                "val_acc": va_acc,
                "val_loss": va_loss,
                "trial_number": trial.number,
                "params": trial.params,
            }

        if va_loss < (best_val_loss - EARLY_STOPPING_MIN_DELTA):
            best_val_loss = va_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(
            f"[trial {trial.number:03d}] "
            f"epoch {epoch:02d}/{MAX_EPOCHS:02d} | "
            f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.4f} | "
            f"patience {epochs_without_improvement}/{patience}"
        )

        if epochs_without_improvement >= patience:
            print(
                f"[trial {trial.number:03d}] early stopping at epoch {epoch:02d} "
                f"(best val_loss {best_val_loss:.4f})"
            )
            break

    # save best checkpoint for this trial
    if best_state is not None:
        torch.save(best_state, OUTPUTS_DIR / f"trial_{trial.number:04d}_best.pt")

    del model
    torch.cuda.empty_cache()

    return float(best_val_acc)


def save_checkpoint(study: optuna.Study, trial: optuna.Trial):
    """
    Persist study progress after every trial.
    """
    try:
        df = study.trials_dataframe()
        df.to_csv(OUTPUTS_DIR / "optuna_trials.csv", index=False)

        best = study.best_trial
        with open(OUTPUTS_DIR / "optuna_best.txt", "w") as f:
            f.write(f"best_value: {best.value}\n")
            f.write(f"best_trial: {best.number}\n")
            for k, v in best.params.items():
                f.write(f"{k}: {v}\n")
    except Exception as e:
        print("[checkpoint] failed:", repr(e))


def evaluate_best_trial(study: optuna.Study):
    """
    Reload the best trial checkpoint and evaluate on test set.
    """
    best_trial = study.best_trial
    ckpt_path = OUTPUTS_DIR / f"trial_{best_trial.number:04d}_best.pt"

    _, _, test_loader = make_loaders(
        batch_size=FIXED_BATCH_SIZE
    )

    model = LinearHead(IN_DIM, N_CLASSES).to(DEVICE)
    checkpoint = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_acc = eval_epoch_classifier(model, test_loader, device=DEVICE)

    print("\nBest trial test evaluation:")
    print(f"  trial: {best_trial.number}")
    print(f"  val_acc: {best_trial.value:.4f}")
    print(f"  test_loss: {test_loss:.4f}")
    print(f"  test_acc: {test_acc:.4f}")

    with open(OUTPUTS_DIR / "final_test_metrics.txt", "w") as f:
        f.write(f"trial: {best_trial.number}\n")
        f.write(f"val_acc: {best_trial.value:.6f}\n")
        f.write(f"test_loss: {test_loss:.6f}\n")
        f.write(f"test_acc: {test_acc:.6f}\n")

    return test_loss, test_acc


def main():
    storage_url = f"sqlite:///{(OUTPUTS_DIR / 'optuna_study.db').as_posix()}"
    study_name = "pathmnist_linear_probe"

    sampler = optuna.samplers.TPESampler(seed=SEED)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=10,
        n_warmup_steps=3,
        interval_steps=1,
    )

    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        storage=storage_url,
        study_name=study_name,
        load_if_exists=True,
    )

    study.optimize(
        objective,
        n_trials=50,
        gc_after_trial=True,
        callbacks=[save_checkpoint],
        catch=(RuntimeError, OSError, ValueError),
    )

    print("\nBest trial:")
    print("  value:", study.best_trial.value)
    print("  params:")
    for k, v in study.best_trial.params.items():
        print(f"    {k}: {v}")

    study.trials_dataframe().to_csv(OUTPUTS_DIR / "optuna_trials.csv", index=False)

    evaluate_best_trial(study)


if __name__ == "__main__":
    main()
