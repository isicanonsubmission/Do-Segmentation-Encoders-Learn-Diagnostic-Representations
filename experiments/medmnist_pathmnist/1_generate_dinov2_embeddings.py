from src.data.medmnist import MedMNIST2DAdapter
from src.embedding.embedding import extract_dinov2_embeddings_2d
from src.utils.utils import set_seed

from experiments.medmnist_pathmnist.config import (
    BACKBONE,
    SEED,
    DEVICE,
    IMAGE_SIZE,
    DATA_ROOT,
    OUTDIR,
    MODEL_CFG,
)


def split_outpath(split: str) -> str:
    if MODEL_CFG.get("save_format") == "sharded":
        return str(OUTDIR / split)
    return str(OUTDIR / f"{split}.npz")


def main():
    if BACKBONE != "dinov2":
        raise RuntimeError('Set BACKBONE = "dinov2" in experiments/medmnist_pathmnist/config.py first.')

    set_seed(SEED)
    OUTDIR.mkdir(parents=True, exist_ok=True)

    train_ds = MedMNIST2DAdapter("pathmnist", "train", str(DATA_ROOT))
    val_ds = MedMNIST2DAdapter("pathmnist", "val", str(DATA_ROOT))
    test_ds = MedMNIST2DAdapter("pathmnist", "test", str(DATA_ROOT))

    extract_dinov2_embeddings_2d(
        train_ds,
        MODEL_CFG,
        IMAGE_SIZE,
        DEVICE,
        outpath=split_outpath("train"),
        save_each=False,
    )
    extract_dinov2_embeddings_2d(
        val_ds,
        MODEL_CFG,
        IMAGE_SIZE,
        DEVICE,
        outpath=split_outpath("val"),
        save_each=False,
    )
    extract_dinov2_embeddings_2d(
        test_ds,
        MODEL_CFG,
        IMAGE_SIZE,
        DEVICE,
        outpath=split_outpath("test"),
        save_each=False,
    )


if __name__ == "__main__":
    main()
