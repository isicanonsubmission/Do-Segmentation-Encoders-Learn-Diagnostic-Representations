from pathlib import Path

import torch


SEED = 42
BACKBONE = "dinov2"  # "medsam", "vanillasam" or "dinov2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = Path("resources/data")
DINOv2_WEIGHTS = Path("resources/dinov2/vit_small_patch14_dinov2/model.safetensors")

BACKBONE_CONFIGS = {
    "medsam": {
        "image_size": 256,
        "outdir": Path("outputs/pathmnist_medsam2_max_shards"),
        "study_name": "pathmnist_medsam_linear_probe",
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
        "outdir": Path("outputs/pathmnist_vanillasam2_max_shards"),
        "study_name": "pathmnist_vanillasam_linear_probe",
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
        "outdir": Path("outputs/pathmnist_dinov2"),
        "study_name": "pathmnist_dinov2_linear_probe",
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
