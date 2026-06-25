from pathlib import Path

SEED = 42
DEVICE = "cuda"
IMAGE_SIZE = 256

DATA_ROOT = Path("resources/data")
OUTDIR = Path("outputs/pathmnist_medsam2")

MODEL_CFG = {
    "checkpoint_path": "resources/medsam2hiera16.pth",
    "yaml_path": "resources/sam2_hiera_t.yaml",
    "batch_size": 32,
    "num_workers": 4,
    "pin_memory": False,
}