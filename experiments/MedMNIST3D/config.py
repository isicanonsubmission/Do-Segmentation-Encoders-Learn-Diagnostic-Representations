from pathlib import Path

import torch


SEED = 42
BACKBONE = "dinov2"  # "medsam", vanillasam or "dinov2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = Path("resources/data")
DATASETS = ["organmnist3d", "fracturemnist3d", "adrenalmnist3d", "vesselmnist3d", "synapsemnist3d", "nodulemnist3d"]
AXIS = 0
DINOv2_WEIGHTS = Path("resources/dinov2/vit_small_patch14_dinov2/model.safetensors")

BACKBONE_CONFIGS = {
    "medsam": {
        "image_size": 256,
        "embeddings_root": Path("outputs/3dMedMNIST_MedSAM"),
        "optimization_root": Path("outputs/3dMedMNIST_MedSAM"),
        "model_cfg": {
            "checkpoint_path": "resources/medsam2hiera16.pth",
            "yaml_path": "resources/sam2_hiera_t.yaml",
            "batch_size": 32,
            "num_workers": 4,
            "pin_memory": False,
            "persistent_workers": True,
            "prefetch_factor": 2,
            "save_format": "sharded",
            "shard_size": 256,
        },
    },
    "vanillasam": {
        "image_size": 256,
        "embeddings_root": Path("outputs/3dMedMNIST_VanillaSAM"),
        "optimization_root": Path("outputs/3dMedMNIST_VanillaSAM"),
        "model_cfg": {
            "checkpoint_path": "resources/hiera_only.pth",
            "yaml_path": "resources/sam2_hiera_t.yaml",
            "batch_size": 32,
            "num_workers": 4,
            "pin_memory": False,
            "persistent_workers": True,
            "prefetch_factor": 2,
            "save_format": "sharded",
            "shard_size": 256,
        },
    },
    "dinov2": {
        "image_size": 224,
        "embeddings_root": Path("outputs/3dMedMNIST_DINOv2"),
        "optimization_root": Path("outputs/3dMedMNIST_DINOv2"),
        "model_cfg": {
            "model_name": "vit_small_patch14_dinov2",
            "pretrained": False,
            "checkpoint_path": str(DINOv2_WEIGHTS),
            "model_img_size": 224,
            "pool": "cls",
            "interpolation": "bicubic",
            "batch_slices": 16,
            "num_workers": 4,
            "pin_memory": False,
            "persistent_workers": True,
            "prefetch_factor": 2,
            "save_format": "sharded",
            "shard_size": 256,
        },
    },
}

if BACKBONE not in BACKBONE_CONFIGS:
    raise ValueError(f"BACKBONE must be one of {sorted(BACKBONE_CONFIGS)}, got {BACKBONE!r}")

_ACTIVE = BACKBONE_CONFIGS[BACKBONE]
IMAGE_SIZE = _ACTIVE["image_size"]
EMBEDDINGS_ROOT = _ACTIVE["embeddings_root"]
OPTIMIZATION_ROOT = _ACTIVE["optimization_root"]
MODEL_CFG = _ACTIVE["model_cfg"]
