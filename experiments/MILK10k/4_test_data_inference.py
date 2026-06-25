from src.data.milk10k import MILK10kDataset
from src.embedding.embedding import extract_dinov2_embeddings_2d, extract_embeddings_2d

from src.data.milk10k import MILK10kEmbeddingDatasetFast, ImputeAndStandardizeMetaWrapper, milk10k_feature_slices
from src.models.heads import Milk10kHead
from src.training.loops import train_one_epoch_multilabel
from src.training.metrics import SoftDiceLoss
from src.utils.utils import set_seed, init_output_bias_from_train_prevalence

from experiments.MILK10k.config import (
    BACKBONE,
    SEED,
    DEVICE,
    IMAGE_SIZE,
    DATA_ROOT,
    OUTDIR,
    OUTDIR_TEST,
    MODEL_CFG,
    EMBEDDING_DIM,
    STUDY_NAME,
    OPTUNA_STORAGE,
)


import numpy as np
import optuna
import torch
import torch.nn as nn
from torch.utils.data import WeightedRandomSampler, DataLoader, Subset
import pandas as pd


def load_best_optuna_params() -> dict:
    try:
        study = optuna.load_study(study_name=STUDY_NAME, storage=OPTUNA_STORAGE)
        best_trial = study.best_trial
    except (KeyError, ValueError) as exc:
        raise RuntimeError(
            f"No completed Optuna study found for BACKBONE={BACKBONE!r} "
            f"(study_name={STUDY_NAME!r}, storage={OPTUNA_STORAGE!r}). "
            "Run `python -m experiments.MILK10k.3_hyperparameter_search` "
            "with this backbone before running test inference."
        ) from exc

    required = {
        "image_hidden_dim",
        "metadata_hidden_dim",
        "fusion_hidden_dim",
        "dropout",
        "lr",
        "weight_decay",
        "dice_w",
        "sampler_alpha",
        "batch_size",
        "epochs",
    }
    missing = sorted(required - set(best_trial.params))
    if missing:
        raise RuntimeError(
            f"Best Optuna trial for BACKBONE={BACKBONE!r} is missing required params: {missing}"
        )

    print(
        f"Loaded best Optuna trial for {BACKBONE}: "
        f"trial={best_trial.number}, value={best_trial.value:.6f}"
    )
    for key in sorted(best_trial.params):
        print(f"  {key}: {best_trial.params[key]}")

    return dict(best_trial.params)


def build_training_config(best_params: dict):
    head_cfg = dict(
        image_hidden_dim=int(best_params["image_hidden_dim"]),
        metadata_hidden_dim=int(best_params["metadata_hidden_dim"]),
        fusion_hidden_dim=int(best_params["fusion_hidden_dim"]),
        dropout=float(best_params["dropout"]),
        image_dim=EMBEDDING_DIM,
        image_metadata_dim=7,
        metadata_dim=4,
        n_images=2,
        n_classes=11,
    )
    training_cfg = dict(
        batch_size=int(best_params["batch_size"]),
        num_workers=0,
        lr=float(best_params["lr"]),
        weight_decay=float(best_params["weight_decay"]),
        epochs=int(best_params["epochs"]),
        dice_w=float(best_params["dice_w"]),
        sampler_alpha=float(best_params["sampler_alpha"]),
    )
    return head_cfg, training_cfg



def main():
    best_params = load_best_optuna_params()
    head_cfg, training_cfg = build_training_config(best_params)

    # First extract test embeddings
    set_seed(SEED)
    OUTDIR_TEST.mkdir(parents=True, exist_ok=True)
    print(str(DATA_ROOT))
    ds = MILK10kDataset(str(DATA_ROOT.joinpath("MILK10k_Test_Input")))

    extractor = extract_dinov2_embeddings_2d if BACKBONE == "dinov2" else extract_embeddings_2d
    extractor(ds, MODEL_CFG, IMAGE_SIZE, DEVICE, outpath=OUTDIR_TEST, only_x=True, save_each=True)

    # Load training metadata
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

    batch_size = training_cfg["batch_size"]
    num_workers = training_cfg["num_workers"]
    lr = training_cfg["lr"]
    weight_decay = training_cfg["weight_decay"]
    epochs = training_cfg["epochs"]
    dice_w = training_cfg["dice_w"]
    sampler_alpha = training_cfg["sampler_alpha"]


    idx_all = np.arange(len(ds))

    ds_imputed = ImputeAndStandardizeMetaWrapper(ds, train_idx=idx_all)


    def class_support(ds_imputed, idx):
        Y = ds_imputed.ds.y[idx]  # [N, C] numpy
        pos = Y.sum(axis=0).astype(int)
        return pos

    train_pos = class_support(ds_imputed, idx_all)
    print("train positives per class:", train_pos.tolist())

    y_train = ds_imputed.ds.y[idx_all].argmax(axis=1)  # ds_fold.ds is the base fast dataset
    class_counts = np.bincount(y_train, minlength=ds_imputed.ds.y.shape[1]).astype(np.float32)
    class_weights = (1.0 / np.maximum(class_counts, 1.0)) ** sampler_alpha
    sample_weights = class_weights[y_train]
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(idx_all),
        replacement=True,
    )

    train_loader = DataLoader(
            Subset(ds_imputed, idx_all),
            batch_size=batch_size,
            sampler=sampler,
            shuffle=False,          # MUST be False with sampler
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
        )


        
    model = Milk10kHead(**head_cfg).to(DEVICE)
    init_output_bias_from_train_prevalence(model, ds_imputed, idx_all, DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    bce = nn.BCEWithLogitsLoss()
    dice = SoftDiceLoss()

        
    def loss_fn(logits, y):
        return (1-dice_w)* bce(logits, y) + dice_w * dice(logits, y)

    best_state = None
    
    for epoch in range(1, epochs + 1):
        tr_loss, tr_f1 = train_one_epoch_multilabel(
            model, train_loader, optimizer, loss_fn=loss_fn, device=DEVICE
        )
        scheduler.step()
        # concise epoch log
        print(
            f"epoch {epoch:02d} | "
            f"train loss {tr_loss:.4f} macroF1@0.5 {tr_f1:.4f} | "
        )

        # restore best
        if best_state is not None:
            model.load_state_dict(best_state)


    CLASS_NAMES = ["AKIEC","BCC","BEN_OTH","BKL","DF","INF","MAL_OTH","MEL","NV","SCCKA","VASC"]

    df_images_test = pd.read_csv(str(DATA_ROOT.joinpath("MILK10k_Test_Metadata.csv")))

    # Dummy labels with the required columns
    df_labels_test = pd.DataFrame({
        "lesion_id": df_images_test["lesion_id"].astype(str).unique()
    })
    for c in CLASS_NAMES:
        df_labels_test[c] = 0.0  # dummy

    # IMPORTANT: use OUTDIR_TEST for test embeddings
    ds_test = MILK10kEmbeddingDatasetFast(
        images_df=df_images_test,
        labels_df=df_labels_test,
        embeddingdir=OUTDIR_TEST,
        embedding_dim=EMBEDDING_DIM,
        cache_embeddings=False,
        preload_embeddings=True,
    )
    test_loader = DataLoader(
        ds_test,
        batch_size=128,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    age_fill = float(ds_imputed.age_fill)
    skin_fill = float(ds_imputed.skin_fill)
    meta_mean = ds_imputed.meta_mean.to(DEVICE)
    meta_std  = ds_imputed.meta_std.to(DEVICE).clamp(min=1e-6)
    clin_monet, derm_monet, patient = milk10k_feature_slices(EMBEDDING_DIM)
    age_idx = patient.start
    skin_idx = patient.start + 2

    @torch.no_grad()
    def normalize_meta_inplace(x):
        # x: [B, 2 * EMBEDDING_DIM + 18] on DEVICE
        # impute age and skin (only if non-finite)
        age = x[:, age_idx]
        skin = x[:, skin_idx]
        age = torch.nan_to_num(age, nan=age_fill, posinf=age_fill, neginf=age_fill)
        skin = torch.nan_to_num(skin, nan=skin_fill, posinf=skin_fill, neginf=skin_fill)
        x[:, age_idx] = age
        x[:, skin_idx] = skin

        # standardize (18 dims: 7+7+4)
        meta = torch.cat([x[:, clin_monet], x[:, derm_monet], x[:, patient]], dim=1).float()
        meta = (meta - meta_mean) / meta_std

        x[:, clin_monet] = meta[:, 0:7].to(x.dtype)
        x[:, derm_monet] = meta[:, 7:14].to(x.dtype)
        x[:, patient] = meta[:, 14:18].to(x.dtype)
        return x
    model.eval()
    rows = []

    with torch.no_grad():
        for x, _, lesion_ids in test_loader:
            x = x.to(DEVICE, non_blocking=True)
            x = normalize_meta_inplace(x)

            logits = model(x)                       # [B,11]
            probs = torch.sigmoid(logits).cpu().numpy()

            for lid, p in zip(lesion_ids, probs):
                rows.append([lid] + p.tolist())

    df_sub = pd.DataFrame(rows, columns=["lesion_id"] + CLASS_NAMES)
    df_sub.to_csv("outputs/submission.csv", index=False)
    print("Wrote submission.csv")
if __name__ == "__main__":
    main()
