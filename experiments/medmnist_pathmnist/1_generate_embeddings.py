
from src.data.medmnist import MedMNIST2DAdapter
from src.embedding.embedding import extract_embeddings_2d
from src.utils.utils import set_seed

from experiments.medmnist_pathmnist.config import (
    SEED, DEVICE, IMAGE_SIZE, DATA_ROOT, OUTDIR, MODEL_CFG
)

def main():
    set_seed(SEED)
    OUTDIR.mkdir(parents=True, exist_ok=True)

    train_ds = MedMNIST2DAdapter("pathmnist", "train", str(DATA_ROOT))
    val_ds   = MedMNIST2DAdapter("pathmnist", "val",   str(DATA_ROOT))
    test_ds  = MedMNIST2DAdapter("pathmnist", "test",  str(DATA_ROOT))

    extract_embeddings_2d(train_ds, MODEL_CFG, IMAGE_SIZE, DEVICE, outpath=str(OUTDIR / "train.npz"), save_each=False)
    extract_embeddings_2d(val_ds,   MODEL_CFG, IMAGE_SIZE, DEVICE, outpath=str(OUTDIR / "val.npz"),   save_each=False)
    extract_embeddings_2d(test_ds,  MODEL_CFG, IMAGE_SIZE, DEVICE, outpath=str(OUTDIR / "test.npz"),  save_each=False)

if __name__ == "__main__":
    main()