from tqdm import tqdm

from src.data.medmnist import MedMNIST3DAdapter
from src.embedding.embedding import extract_dinov2_embeddings_3d
from src.utils.utils import set_seed

from experiments.MedMNIST3D.config import (
    BACKBONE,
    SEED,
    DEVICE,
    IMAGE_SIZE,
    DATA_ROOT,
    EMBEDDINGS_ROOT,
    MODEL_CFG,
    DATASETS,
    AXIS,
)


def main():
    if BACKBONE != "dinov2":
        raise RuntimeError('Set BACKBONE = "dinov2" in experiments/MedMNIST3D/config.py first.')

    set_seed(SEED)
    pbar = tqdm(DATASETS)
    for dataset in pbar:
        pbar.set_description(f"Dataset: {dataset}")

        outdir_dataset = EMBEDDINGS_ROOT.joinpath(dataset)
        outdir_dataset.mkdir(parents=True, exist_ok=True)

        train_ds = MedMNIST3DAdapter(dataset, "train", str(DATA_ROOT))
        val_ds = MedMNIST3DAdapter(dataset, "val", str(DATA_ROOT))
        test_ds = MedMNIST3DAdapter(dataset, "test", str(DATA_ROOT))

        extract_dinov2_embeddings_3d(
            train_ds,
            MODEL_CFG,
            IMAGE_SIZE,
            DEVICE,
            outpath=str(outdir_dataset.joinpath("train")),
            axis=AXIS,
            save_each=True,
        )
        extract_dinov2_embeddings_3d(
            val_ds,
            MODEL_CFG,
            IMAGE_SIZE,
            DEVICE,
            outpath=str(outdir_dataset.joinpath("val")),
            axis=AXIS,
            save_each=True,
        )
        extract_dinov2_embeddings_3d(
            test_ds,
            MODEL_CFG,
            IMAGE_SIZE,
            DEVICE,
            outpath=str(outdir_dataset.joinpath("test")),
            axis=AXIS,
            save_each=True,
        )


if __name__ == "__main__":
    main()
