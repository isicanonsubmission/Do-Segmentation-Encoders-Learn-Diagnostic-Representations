from src.data.milk10k import MILK10kDataset
from src.embedding.embedding import extract_embeddings_2d
from src.utils.utils import set_seed

from experiments.MILK10k.config import (
    SEED, DEVICE, IMAGE_SIZE, DATA_ROOT, OUTDIR, MODEL_CFG
)

def main():
    set_seed(SEED)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    print(str(DATA_ROOT))
    ds = MILK10kDataset(str(DATA_ROOT.joinpath("MILK10k_Training_Input")))

    extract_embeddings_2d(ds, MODEL_CFG, IMAGE_SIZE, DEVICE, outpath=OUTDIR, only_x=True, save_each=True)

if __name__ == "__main__":
    main()
