from src.data.milk10k import MILK10kDataset
from src.embedding.embedding import extract_dinov2_embeddings_2d, extract_embeddings_2d
from src.utils.utils import set_seed

from experiments.MILK10k.config import (
    BACKBONE, SEED, DEVICE, IMAGE_SIZE, DATA_ROOT, OUTDIR, MODEL_CFG
)

def main():
    set_seed(SEED)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    print(str(DATA_ROOT))
    ds = MILK10kDataset(str(DATA_ROOT.joinpath("MILK10k_Training_Input")))

    extractor = extract_dinov2_embeddings_2d if BACKBONE == "dinov2" else extract_embeddings_2d
    extractor(ds, MODEL_CFG, IMAGE_SIZE, DEVICE, outpath=OUTDIR, only_x=True, save_each=True)

if __name__ == "__main__":
    main()
