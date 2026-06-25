from pathlib import Path
import torch
from torch.utils.data import DataLoader, ConcatDataset, Dataset
from tqdm import tqdm
import gc
import optuna
from medmnist import INFO
from time import perf_counter
import numpy as np

from src.training.loops import run_epoch_classifier
from src.training.metrics import classification_report_after_run
from src.utils.utils import set_seed, build_loss_weight
from src.utils.shard_io import infer_archive_format, iter_embedding_samples
from src.models.heads import WeightedSumClassifier

from experiments.MedMNIST3D.config import SEED, DEVICE, EMBEDDINGS_ROOT, DATASETS, OPTIMIZATION_ROOT


class InMemoryFixedDepthEmbeddingDataset(Dataset):
    def __init__(self, X, y, *, num_outputs: int | None = None):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        if X.ndim != 3:
            raise ValueError(f"Expected X to have shape (N, S, C), got {X.shape}")

        self.X = torch.from_numpy(X).to(torch.float32)
        self.num_slices = int(X.shape[1])
        self.embed_dim = int(X.shape[2])

        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]

        if y.ndim == 1:
            self.task = "multiclass"
            labels = y.astype(np.int64)
            inferred_outputs = int(labels.max()) + 1 if labels.size else 0
            self.num_outputs = int(num_outputs or inferred_outputs)
            self.class_counts = np.bincount(labels, minlength=self.num_outputs)
            self.y = torch.from_numpy(labels).to(torch.long)
        elif y.ndim == 2:
            self.task = "multilabel"
            labels = y.astype(np.float32)
            self.num_outputs = int(num_outputs or labels.shape[1])
            self.class_counts = labels.astype(np.int64).sum(axis=0)
            self.y = torch.from_numpy(labels).to(torch.float32)
        else:
            raise ValueError(f"Unsupported y shape: {y.shape}")

    @property
    def is_multilabel(self) -> bool:
        return self.task == "multilabel"

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_embeddings(path: str | Path, *, deduplicate: bool = True, num_outputs: int | None = None):
    path = Path(path)
    archive_format = infer_archive_format(path)
    start = perf_counter()

    Xs = []
    ys = []
    seen_uids = set()
    duplicate_count = 0
    for sample in iter_embedding_samples(path):
        uid = sample["uid"]
        if deduplicate and uid in seen_uids:
            duplicate_count += 1
            continue
        seen_uids.add(uid)
        Xs.append(np.asarray(sample["X"], dtype=np.float32))
        ys.append(np.asarray(sample["y"]))

    X = np.stack(Xs, axis=0)
    y = np.stack(ys, axis=0)
    dataset = InMemoryFixedDepthEmbeddingDataset(X, y, num_outputs=num_outputs)
    elapsed = perf_counter() - start
    print(
        f"Loaded {path} ({archive_format}) into RAM: "
        f"X={X.shape}, y={y.shape}, duplicates_skipped={duplicate_count}, time={elapsed:.2f}s"
    )
    return dataset

def train_single_dataset(train_ds, val_ds, params, device, trial=None):
    multilabel = train_ds.is_multilabel

    class_w = build_loss_weight(train_ds, device) if params["use_class_weights"] else None

    train_loader = DataLoader(
        train_ds,
        batch_size=params["batch_size"],
        shuffle=True,
        num_workers=params["num_workers"],
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=params["batch_size"],
        shuffle=False,
        num_workers=params["num_workers"],
        pin_memory=(device == "cuda"),
    )

    model = WeightedSumClassifier(
        embed_dim=params["embed_dim"],
        num_outputs=params["num_outputs"],
        hidden=params["hidden"],
        dropout=params["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )

    selection_name = None
    best_val_metric = -float("inf")
    best_epoch = 0
    epochs_wo_improve = 0
    min_delta = 1e-4

    for ep in range(1, params["epochs"] + 1):
        train_start = perf_counter()
        tr = run_epoch_classifier(
            model, train_loader, optimizer, device,
            multilabel, train=True, class_w=class_w
        )
        train_seconds = perf_counter() - train_start
        val_start = perf_counter()
        va = run_epoch_classifier(
            model, val_loader, None, device,
            multilabel, train=False, class_w=class_w
        )
        val_seconds = perf_counter() - val_start

        if selection_name is None:
            selection_name = va["selection_name"]

        msg = (
            f"[{ep:03d}/{params['epochs']:03d}] "
            f"train loss={tr['loss']:.4f} acc={tr['accuracy']:.4f} macro_f1={tr['macro_f1']:.4f} | "
            f"val loss={va['loss']:.4f} acc={va['accuracy']:.4f} macro_f1={va['macro_f1']:.4f} | "
            f"time train {train_seconds:.2f}s val {val_seconds:.2f}s"
        )
        if "balanced_accuracy" in tr:
            msg += f" bal_acc={tr['balanced_accuracy']:.4f}"
        if "balanced_accuracy" in va:
            msg += f" val_bal_acc={va['balanced_accuracy']:.4f}"
        print(msg)

        val_metric = va["selection_metric"]

        if trial is not None:
            trial.report(val_metric, step=ep)
            if trial.should_prune():
                del model, optimizer, train_loader, val_loader
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise optuna.TrialPruned()

        if val_metric > best_val_metric + min_delta:
            best_val_metric = val_metric
            best_epoch = ep
            epochs_wo_improve = 0
        else:
            epochs_wo_improve += 1
            if epochs_wo_improve >= params["patience"]:
                break

    del model, optimizer, train_loader, val_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "best_val_metric": best_val_metric,
        "best_epoch": best_epoch,
        "selection_name": selection_name,
    }


def objective_factory(train_ds, val_ds, device):
    def objective(trial):
        params = {
            "embed_dim": train_ds.embed_dim,
            "num_outputs": train_ds.num_outputs,
            "epochs": 100,
            "num_workers": 0,
            "hidden": trial.suggest_categorical("hidden", [8, 16, 32, 64, 128]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.7),
            "lr": trial.suggest_float("lr", 1e-5, 3e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512, 1024]),
            "use_class_weights": trial.suggest_categorical("use_class_weights", [False, True]),
            "patience": trial.suggest_categorical("patience", [5, 8, 10, 15]),
        }

        result = train_single_dataset(train_ds, val_ds, params, device, trial=trial)

        # Save extra info for later inspection / final retraining
        trial.set_user_attr("best_epoch", result["best_epoch"])
        trial.set_user_attr("selection_name", result["selection_name"])

        return result["best_val_metric"]

    return objective


def fit_full_and_test(train_ds, val_ds, test_ds, params, device):
    full_train_ds = ConcatDataset([train_ds, val_ds])
    multilabel = train_ds.is_multilabel

    class_w = build_loss_weight(train_ds, device) if params["use_class_weights"] else None

    train_loader = DataLoader(
        full_train_ds,
        batch_size=params["batch_size"],
        shuffle=True,
        num_workers=params["num_workers"],
        pin_memory=(device == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=params["batch_size"],
        shuffle=False,
        num_workers=params["num_workers"],
        pin_memory=(device == "cuda"),
    )

    model = WeightedSumClassifier(
        embed_dim=params["embed_dim"],
        num_outputs=params["num_outputs"],
        hidden=params["hidden"],
        dropout=params["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )

    for ep in range(1, params["final_epochs"] + 1):
        train_start = perf_counter()
        tr = run_epoch_classifier(
            model, train_loader, optimizer, device,
            multilabel, train=True, class_w=class_w
        )
        train_seconds = perf_counter() - train_start

        msg = (
            f"[FULL {ep:03d}/{params['final_epochs']:03d}] "
            f"train loss={tr['loss']:.4f} acc={tr['accuracy']:.4f} macro_f1={tr['macro_f1']:.4f} | "
            f"time train {train_seconds:.2f}s"
        )
        if "balanced_accuracy" in tr:
            msg += f" bal_acc={tr['balanced_accuracy']:.4f}"
        print(msg)

    te = run_epoch_classifier(
        model, test_loader, None, device,
        multilabel, train=False, class_w=class_w
    )

    msg = (
        f"TEST: loss={te['loss']:.4f} "
        f"acc={te['accuracy']:.4f} "
        f"macro_f1={te['macro_f1']:.4f}"
    )
    if "balanced_accuracy" in te:
        msg += f" bal_acc={te['balanced_accuracy']:.4f}"
    print(msg)

    return model, test_loader, te


def main():
    set_seed(SEED)

    for dataset in tqdm(DATASETS):
        outdir_dataset = EMBEDDINGS_ROOT / dataset
        optimization_dir = OPTIMIZATION_ROOT
        optimization_dir.mkdir(parents=True, exist_ok=True)

        storage_url = f"sqlite:///{optimization_dir / (dataset+'.db')}"
        study_name = dataset

        train_ds = load_embeddings(outdir_dataset / "train")
        val_ds = load_embeddings(outdir_dataset / "val", num_outputs=train_ds.num_outputs)
        test_ds = load_embeddings(outdir_dataset / "test", num_outputs=train_ds.num_outputs)

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
            storage=storage_url,
            study_name=study_name,
            load_if_exists=True,
        )

        study.optimize(
            objective_factory(train_ds, val_ds, DEVICE),
            n_trials=200,
            gc_after_trial=True,
            catch=(RuntimeError, ValueError, OSError),
        )

        print(f"\nBest trial for {dataset}:")
        print("  value:", study.best_trial.value)
        print("  params:")
        for k, v in study.best_trial.params.items():
            print(f"    {k}: {v}")

        best_epoch = study.best_trial.user_attrs.get("best_epoch", 40)
        selection_name = study.best_trial.user_attrs.get("selection_name", "selection_metric")

        print(f"  best_epoch: {best_epoch}")
        print(f"  selection_name: {selection_name}")

        best_params = {
            **study.best_trial.params,
            "embed_dim": train_ds.embed_dim,
            "num_outputs": train_ds.num_outputs,
            "num_workers": 0,
            "final_epochs": best_epoch,
        }

        model, test_loader, te = fit_full_and_test(
            train_ds=train_ds,
            val_ds=val_ds,
            test_ds=test_ds,
            params=best_params,
            device=DEVICE,
        )

        stats = {
            "test": te,
            "best_val_selection_metric": study.best_trial.value,
            "selection_name": selection_name,
            "best_epoch": best_epoch,
            "multilabel": train_ds.is_multilabel,
            "num_slices": train_ds.num_slices,
            "embed_dim": train_ds.embed_dim,
            "num_outputs": train_ds.num_outputs,
            "class_counts": train_ds.class_counts,
        }

        print(
            f"{dataset}: selected by {stats['selection_name']}="
            f"{stats['best_val_selection_metric']:.4f} at epoch {stats['best_epoch']}"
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

        del model, test_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
