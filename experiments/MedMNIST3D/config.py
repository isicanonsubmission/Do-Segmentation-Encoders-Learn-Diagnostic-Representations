from pathlib import Path

SEED = 42
DEVICE = "cuda"
IMAGE_SIZE = 256

DATA_ROOT = Path("resources/data")
EMBEDDINGS_ROOT = Path("outputs/embeddings/3dMedMNIST")
OPTIMIZATION_ROOT = Path("outputs/")

DATASETS = ["organmnist3d", "fracturemnist3d", "adrenalmnist3d", "vesselmnist3d", "synapsemnist3d", "nodulemnist3d"]

AXIS = 0

MODEL_CFG = {
    "checkpoint_path": "resources/hiera_only.pth",
    "yaml_path": "resources/sam2_hiera_t.yaml",
    "batch_size": 32,
    "num_workers": 4,
    "pin_memory": False,
}