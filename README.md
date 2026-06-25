# Generalized Foundational Embeddings - Project Guide

This repository builds Hiera- and DINOv2-based embeddings and lightweight classifiers for diverse tasks.

Implemented experiment tracks:
- `experiments/medmnist_pathmnist`: 2D PathMNIST embedding extraction + linear probe + Optuna search.
- `experiments/MedMNIST3D`: 3D MedMNIST slice-wise embedding extraction + weighted-slice classifier + Optuna search.
- `experiments/isic2020`: ISIC 2020 train/val/test split creation + 2D embedding extraction + linear probe Optuna search.

## Repository Structure

- `src/embedding/`: Hiera/DINOv2 model helpers, preprocessing, and embedding extraction functions.
- `src/data/`: dataset adapters (`MedMNIST2DAdapter`, `MedMNIST3DAdapter`) and embedding datasets.
- `src/models/heads.py`: Final task models: `LinearHead` and `WeightedSumClassifier` for the two example tasks.
- `src/training/`: train/eval loops and metrics.
- `experiments/`: runnable pipelines for 2D and 3D settings.
- `resources/`: model weights/config (`hiera_only.pth`, `sam2_hiera_t.yaml`) and example notebooks.
- `outputs/`: generated embeddings, Optuna studies (`.db`), and search artifacts.

## Environment Setup

From repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Core Inputs and Defaults

Configured in:
- `experiments/{TASK}/config.py`

Set `BACKBONE = "medsam"` or `BACKBONE = "dinov2"` in the relevant config file to switch embedding/training mode.

Important defaults:
- `DEVICE = "cuda"`
- `IMAGE_SIZE = 256`
- Hiera weights: `resources/hiera_only.pth`
- Hiera config: `resources/sam2_hiera_t.yaml`
- DINOv2 weights: `resources/dinov2/vit_small_patch14_dinov2/model.safetensors`
- Data root: `resources/data`

If you want CPU execution, change `DEVICE` to `"cpu"` in the corresponding config file.

## Example usage: 3D MedMNIST Pipeline

Datasets currently configured:
- `organmnist3d`
- `fracturemnist3d`
- `adrenalmnist3d`
- `vesselmnist3d`
- `synapsemnist3d`
- `nodulemnist3d`

### 1) Generate per-volume embeddings

```bash
python experiments/MedMNIST3D/1_generate_embeddings.py
```

For DINOv2 embeddings, first set `BACKBONE = "dinov2"` in `experiments/{TASK}/config.py` and run the normal generators:

```bash
python experiments/medmnist_pathmnist/1_generate_embeddings.py
python experiments/MedMNIST3D/1_generate_embeddings.py
```

The PathMNIST probe scripts read whichever embedding root `BACKBONE` selects:

```bash
python experiments/medmnist_pathmnist/2_linear_probe.py
python experiments/medmnist_pathmnist/3_hyperparameter_search.py
```

### ISIC 2020 Pipeline

ISIC 2020 expects the challenge-style files under `resources/data/isic2020`:
- `ISIC_2020_Training_GroundTruth.csv`
- `ISIC_2020_Training_Duplicates.csv`
- `ISIC_*.jpg`

Create deterministic patient/duplicate-aware train/val/test split CSVs:

```bash
python experiments/isic2020/0_create_splits.py
```

Then generate embeddings and run the linear-probe Optuna search:

```bash
python experiments/isic2020/1_generate_embeddings.py
python experiments/isic2020/3_hyperparameter_search.py
```

Default 3D output roots:
- Hiera: `outputs/3dMedMNIST_MedSAM/<dataset>/<split>/`
- DINOv2: `outputs/3dMedMNIST_DINOv2/<dataset>/<split>/`

The 3D probe/search/export scripts read whichever embedding root `BACKBONE` selects:

```bash
python experiments/MedMNIST3D/2_simple_probe.py
python experiments/MedMNIST3D/3_hyperparameter_search.py
python experiments/MedMNIST3D/4_export_hyperparameter_results.py
```

Each per-sample file stores:
- `X`: slice embeddings with shape `(S, C)`
- `y`: target
- `uid`: sample identifier

### 2) Train baseline weighted-slice probe

```bash
python experiments/MedMNIST3D/2_simple_probe.py
```

Behavior:
- Loads fixed-depth embedding datasets from per-sample `.npz` files
- Trains `WeightedSumClassifier`
- Selects best model using validation selection metric
- Prints test metrics and sklearn classification report

### 3) Run Optuna search on probe hyperparameters

```bash
python experiments/MedMNIST3D/3_hyperparameter_search.py
```

Behavior:
- Runs a separate Optuna study per 3D dataset
- Saves study DB under `outputs/<dataset>.db`
- Retrains best configuration and evaluates on test split

## Data Loading Notes

- MedMNIST adapters are created with `download=True` by default, so missing MedMNIST data is downloaded to `resources/data` when scripts run.
- 2D adapters return tensor samples via `torchvision.transforms.ToTensor()`.
- 3D adapters return volumes and labels, then preprocessing handles normalization, axis handling, resize, and ImageNet normalization before backbone inference.

## Model and Embedding Details

- Hiera features come from a local checkpoint + YAML config.
- DINOv2 backbones are created with `timm` and load local weights from `checkpoint_path` in `config.py`.
- Hiera extraction uses the final Hiera stage with global average pooling.
- DINOv2 extraction uses the class token by default; set `MODEL_CFG["pool"] = "patch_mean"` to average patch tokens instead.
- 2D extraction saves one embedding vector per image.
- 3D extraction creates one embedding vector per slice and stores `(S, C)` per volume.

## Useful Notebooks

Examples are available in `resources/examples/`:
- `2D_embedding_generation.ipynb`
- `3D_embedding_generation.ipynb`
- `optuna_search.ipynb`
- `2D_from_src.ipynb`
- `3D_from_src.ipynb`

## Troubleshooting

- CUDA errors: switch `DEVICE` to `"cpu"` or reduce batch sizes in config/scripts.
- Missing checkpoint/config: verify `resources/hiera_only.pth` and `resources/sam2_hiera_t.yaml` exist.
- No `.npz` found errors in probe scripts: run embedding generation first for that experiment.
