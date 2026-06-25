from pathlib import Path

import torch


SEED = 42
BACKBONE = "dinov2"  # "medsam", "vanillasam" or "dinov2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = Path("resources/data/milk10k/")
DINOv2_WEIGHTS = Path("resources/dinov2/vit_small_patch14_dinov2/model.safetensors")

BACKBONE_CONFIGS = {
    "medsam": {
        "image_size": 256,
        "embedding_dim": 768,
        "outdir": Path("outputs/embeddings/milk10k_medsam"),
        "outdir_test": Path("outputs/embeddings/milk10k_test_medsam"),
        "study_name": "milk10k_medsam_probe",
        "optuna_storage": "sqlite:///outputs/optuna_milk10k_medsam.db",
        "optuna_trials_csv": Path("outputs/optuna_milk10k_medsam_trials.csv"),
        "optuna_best_txt": Path("outputs/optuna_milk10k_medsam_best.txt"),
        "model_cfg": {
            "checkpoint_path": "resources/medsam2hiera16.pth",
            "yaml_path": "resources/sam2_hiera_t.yaml",
            "batch_size": 32,
            "num_workers": 4,
            "pin_memory": False,
        },
    },
    "vanillasam": {
        "image_size": 256,
        "embedding_dim": 768,
        "outdir": Path("outputs/embeddings/milk10k"),
        "outdir_test": Path("outputs/embeddings/milk10k_test"),
        "study_name": "milk10k_hiera_probe",
        "optuna_storage": "sqlite:///outputs/optuna_milk10k.db",
        "optuna_trials_csv": Path("outputs/optuna_milk10k_trials.csv"),
        "optuna_best_txt": Path("outputs/optuna_milk10k_best.txt"),
        "model_cfg": {
            "checkpoint_path": "resources/hiera_only.pth",
            "yaml_path": "resources/sam2_hiera_t.yaml",
            "batch_size": 32,
            "num_workers": 4,
            "pin_memory": False,
        },
    },
    "dinov2": {
        "image_size": 224,
        "embedding_dim": 384,
        "outdir": Path("outputs/embeddings/milk10k_dinov2"),
        "outdir_test": Path("outputs/embeddings/milk10k_test_dinov2"),
        "study_name": "milk10k_dinov2_probe",
        "optuna_storage": "sqlite:///outputs/optuna_milk10k_dinov2.db",
        "optuna_trials_csv": Path("outputs/optuna_milk10k_dinov2_trials.csv"),
        "optuna_best_txt": Path("outputs/optuna_milk10k_dinov2_best.txt"),
        "model_cfg": {
            "model_name": "vit_small_patch14_dinov2",
            "pretrained": False,
            "checkpoint_path": str(DINOv2_WEIGHTS),
            "model_img_size": 224,
            "pool": "cls",
            "interpolation": "bicubic",
            "embedding_dim": 384,
            "batch_size": 32,
            "num_workers": 4,
            "pin_memory": False,
        },
    },
}

if BACKBONE not in BACKBONE_CONFIGS:
    raise ValueError(f"BACKBONE must be one of {sorted(BACKBONE_CONFIGS)}, got {BACKBONE!r}")

_ACTIVE = BACKBONE_CONFIGS[BACKBONE]
IMAGE_SIZE = _ACTIVE["image_size"]
EMBEDDING_DIM = _ACTIVE["embedding_dim"]
OUTDIR = _ACTIVE["outdir"]
OUTDIR_TEST = _ACTIVE["outdir_test"]
STUDY_NAME = _ACTIVE["study_name"]
OPTUNA_STORAGE = _ACTIVE["optuna_storage"]
OPTUNA_TRIALS_CSV = _ACTIVE["optuna_trials_csv"]
OPTUNA_BEST_TXT = _ACTIVE["optuna_best_txt"]
MODEL_CFG = _ACTIVE["model_cfg"]
