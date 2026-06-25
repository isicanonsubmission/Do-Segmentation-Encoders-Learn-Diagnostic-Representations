import json

from src.data.isic2020 import Isic2020Adapter
from src.data.isic2020_splits import SUMMARY_FILE_NAME, create_grouped_stratified_splits
from src.embedding.embedding import extract_dinov2_embeddings_2d, extract_embeddings_2d
from src.utils.utils import set_seed

from experiments.isic2020.config import (
    BACKBONE,
    DATA_ROOT,
    DEVICE,
    IMAGE_SIZE,
    MODEL_CFG,
    OUTDIR,
    SEED,
    SPLIT_DIR,
    TARGET,
    TEST_FRACTION,
    TRAIN_FRACTION,
    VAL_FRACTION,
)


def split_outpath(split: str) -> str:
    if MODEL_CFG.get("save_format") == "sharded":
        return str(OUTDIR / split)
    return str(OUTDIR / f"{split}.npz")


def ensure_splits() -> dict:
    return create_grouped_stratified_splits(
        DATA_ROOT,
        split_dir=SPLIT_DIR,
        ratios=(TRAIN_FRACTION, VAL_FRACTION, TEST_FRACTION),
        seed=SEED,
        overwrite=False,
    )


def write_dataset_metadata(train_ds, val_ds, test_ds, split_summary: dict) -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    split_summary_path = SPLIT_DIR / SUMMARY_FILE_NAME
    metadata = {
        "dataset": "isic2020",
        "target": TARGET,
        "label_map": train_ds.label_map,
        "class_names": train_ds.class_names,
        "data_root": str(DATA_ROOT),
        "split_dir": str(SPLIT_DIR),
        "split_summary_path": str(split_summary_path),
        "split_summary": split_summary,
        "splits": {
            "train": len(train_ds),
            "val": len(val_ds),
            "test": len(test_ds),
        },
    }
    with open(OUTDIR / "dataset_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def main():
    set_seed(SEED)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    split_summary = ensure_splits()

    train_ds = Isic2020Adapter(
        DATA_ROOT,
        "train",
        target=TARGET,
        image_size=IMAGE_SIZE,
        split_dir=SPLIT_DIR,
    )
    val_ds = Isic2020Adapter(
        DATA_ROOT,
        "val",
        target=TARGET,
        label_map=train_ds.label_map,
        image_size=IMAGE_SIZE,
        split_dir=SPLIT_DIR,
    )
    test_ds = Isic2020Adapter(
        DATA_ROOT,
        "test",
        target=TARGET,
        label_map=train_ds.label_map,
        image_size=IMAGE_SIZE,
        split_dir=SPLIT_DIR,
    )
    write_dataset_metadata(train_ds, val_ds, test_ds, split_summary)

    extractor = extract_dinov2_embeddings_2d if BACKBONE == "dinov2" else extract_embeddings_2d

    extractor(train_ds, MODEL_CFG, IMAGE_SIZE, DEVICE, outpath=split_outpath("train"), save_each=False)
    extractor(val_ds, MODEL_CFG, IMAGE_SIZE, DEVICE, outpath=split_outpath("val"), save_each=False)
    extractor(test_ds, MODEL_CFG, IMAGE_SIZE, DEVICE, outpath=split_outpath("test"), save_each=False)


if __name__ == "__main__":
    main()
