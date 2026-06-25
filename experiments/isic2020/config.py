from pathlib import Path

import torch


SEED = 42
BACKBONE = "vanillasam"  # "medsam", "vanillasam" or "dinov2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = Path("resources/data/isic2020")
SPLIT_DIR = DATA_ROOT / "splits"
TARGET = "target"  # "target", "benign_malignant", or "diagnosis"
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
DINOv2_WEIGHTS = Path("resources/dinov2/vit_small_patch14_dinov2/model.safetensors")

EXPERIMENT_NAME = f"isic2020_{TARGET}_{BACKBONE}"

BACKBONE_CONFIGS = {
    "medsam": {
        "image_size": 256,
        "outdir": Path(f"outputs/{EXPERIMENT_NAME}"),
        "study_name": f"{EXPERIMENT_NAME}_linear_probe",
        "model_cfg": {
            "checkpoint_path": "resources/medsam2hiera16.pth",
            "yaml_path": "resources/sam2_hiera_t.yaml",
            "batch_size": 32,
            "num_workers": 4,
            "pin_memory": False,
            "save_format": "sharded",
            "shard_size": 1024,
        },
    },
    "vanillasam": {
        "image_size": 256,
        "outdir": Path(f"outputs/{EXPERIMENT_NAME}"),
        "study_name": f"{EXPERIMENT_NAME}_linear_probe",
        "model_cfg": {
            "checkpoint_path": "resources/hiera_only.pth",
            "yaml_path": "resources/sam2_hiera_t.yaml",
            "batch_size": 32,
            "num_workers": 4,
            "pin_memory": False,
            "persistent_workers": True,
            "prefetch_factor": 2,
            "save_format": "sharded",
            "shard_size": 1024,
        },
    },
    "dinov2": {
        "image_size": 224,
        "outdir": Path(f"outputs/{EXPERIMENT_NAME}"),
        "study_name": f"{EXPERIMENT_NAME}_linear_probe",
        "model_cfg": {
            "model_name": "vit_small_patch14_dinov2",
            "pretrained": False,
            "checkpoint_path": str(DINOv2_WEIGHTS),
            "model_img_size": 224,
            "pool": "cls",
            "interpolation": "bicubic",
            "batch_size": 32,
            "num_workers": 4,
            "pin_memory": False,
            "save_format": "sharded",
            "shard_size": 1024,
        },
    },
}

if BACKBONE not in BACKBONE_CONFIGS:
    raise ValueError(f"BACKBONE must be one of {sorted(BACKBONE_CONFIGS)}, got {BACKBONE!r}")

_ACTIVE = BACKBONE_CONFIGS[BACKBONE]
IMAGE_SIZE = _ACTIVE["image_size"]
OUTDIR = _ACTIVE["outdir"]
STUDY_NAME = _ACTIVE["study_name"]
MODEL_CFG = _ACTIVE["model_cfg"]
