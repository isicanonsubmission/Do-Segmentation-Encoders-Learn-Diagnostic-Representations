import json

from src.data.derm7pt import Derm7ptAdapter
from src.embedding.embedding import extract_dinov2_embeddings_2d, extract_embeddings_2d
from src.utils.utils import set_seed

from experiments.derm7pt.config import (
    BACKBONE,
    DATA_ROOT,
    DEVICE,
    IMAGE_KIND,
    IMAGE_SIZE,
    MODEL_CFG,
    OUTDIR,
    SEED,
    TARGET,
)


def split_outpath(split: str) -> str:
    if MODEL_CFG.get("save_format") == "sharded":
        return str(OUTDIR / split)
    return str(OUTDIR / f"{split}.npz")


def write_dataset_metadata(train_ds, val_ds, test_ds) -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset": "derm7pt",
        "image_kind": IMAGE_KIND,
        "target": TARGET,
        "label_map": train_ds.label_map,
        "class_names": train_ds.class_names,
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

    train_ds = Derm7ptAdapter(
        DATA_ROOT,
        "train",
        image_kind=IMAGE_KIND,
        target=TARGET,
        image_size=IMAGE_SIZE,
    )
    val_ds = Derm7ptAdapter(
        DATA_ROOT,
        "val",
        image_kind=IMAGE_KIND,
        target=TARGET,
        label_map=train_ds.label_map,
        image_size=IMAGE_SIZE,
    )
    test_ds = Derm7ptAdapter(
        DATA_ROOT,
        "test",
        image_kind=IMAGE_KIND,
        target=TARGET,
        label_map=train_ds.label_map,
        image_size=IMAGE_SIZE,
    )
    write_dataset_metadata(train_ds, val_ds, test_ds)

    extractor = extract_dinov2_embeddings_2d if BACKBONE == "dinov2" else extract_embeddings_2d

    extractor(train_ds, MODEL_CFG, IMAGE_SIZE, DEVICE, outpath=split_outpath("train"), save_each=False)
    extractor(val_ds, MODEL_CFG, IMAGE_SIZE, DEVICE, outpath=split_outpath("val"), save_each=False)
    extractor(test_ds, MODEL_CFG, IMAGE_SIZE, DEVICE, outpath=split_outpath("test"), save_each=False)


if __name__ == "__main__":
    main()
