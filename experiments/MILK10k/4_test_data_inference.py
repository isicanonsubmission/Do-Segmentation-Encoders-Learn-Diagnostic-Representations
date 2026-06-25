from src.data.milk10k import MILK10kDataset
from src.embedding.embedding import extract_embeddings_2d

from src.data.milk10k import MILK10kEmbeddingDatasetFast, ImputeAndStandardizeMetaWrapper
from src.models.heads import Milk10kHead
from src.training.loops import train_one_epoch_multilabel, eval_one_epoch_multilabel
from src.training.metrics import SoftDiceLoss
from src.utils.utils import set_seed, init_output_bias_from_train_prevalence, compute_pos_weight_from_indices

from experiments.MILK10k.config import (
    SEED, DEVICE, IMAGE_SIZE, DATA_ROOT, OUTDIR, OUTDIR_TEST, MODEL_CFG
)


import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import WeightedRandomSampler, DataLoader, Subset
import pandas as pd
from sklearn.model_selection import StratifiedKFold



def main():

    # First extract test embeddings
    set_seed(SEED)
    OUTDIR_TEST.mkdir(parents=True, exist_ok=True)
    print(str(DATA_ROOT))
    ds = MILK10kDataset(str(DATA_ROOT.joinpath("MILK10k_Test_Input")))

    extract_embeddings_2d(ds, MODEL_CFG, IMAGE_SIZE, DEVICE, outpath=OUTDIR_TEST, only_x=True, save_each=True)

    # Load training metadata
    df_images = pd.read_csv(str(DATA_ROOT.joinpath("MILK10k_Training_Metadata.csv")))
    df_labels = pd.read_csv(str(DATA_ROOT.joinpath("MILK10k_Training_GroundTruth.csv")))

    # ds = MILK10kEmbeddingDataset(df_images, df_labels, OUTDIR)
    ds = MILK10kEmbeddingDatasetFast(df_images, df_labels, OUTDIR, cache_embeddings=False, preload_embeddings=True)

    # ---- hyperparams for the head + training ----
    head_cfg = dict(
        image_hidden_dim=192,
        metadata_hidden_dim=64,
        fusion_hidden_dim=96,
        dropout=0.5,
        image_dim=768,
        image_metadata_dim=7,
        metadata_dim=4,
        n_images=2,
        n_classes=11,
    )

    batch_size = 32
    num_workers = 0
    lr = 2e-4
    weight_decay = 1e-4
    epochs = 24
    dice_w = 0.44
    sampler_alpha = 0.31  # 0.0 -> uniform sampling, 1.0 -> full inverse-frequency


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

    @torch.no_grad()
    def normalize_meta_inplace(x):
        # x: [B,1554] on DEVICE
        # impute age and skin (only if non-finite)
        age = x[:, 1550]
        skin = x[:, 1552]
        age = torch.nan_to_num(age, nan=age_fill, posinf=age_fill, neginf=age_fill)
        skin = torch.nan_to_num(skin, nan=skin_fill, posinf=skin_fill, neginf=skin_fill)
        x[:, 1550] = age
        x[:, 1552] = skin

        # standardize (18 dims: 7+7+4)
        meta = torch.cat([x[:, 768:775], x[:, 1543:1550], x[:, 1550:1554]], dim=1).float()
        meta = (meta - meta_mean) / meta_std

        x[:, 768:775] = meta[:, 0:7].to(x.dtype)
        x[:, 1543:1550] = meta[:, 7:14].to(x.dtype)
        x[:, 1550:1554] = meta[:, 14:18].to(x.dtype)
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