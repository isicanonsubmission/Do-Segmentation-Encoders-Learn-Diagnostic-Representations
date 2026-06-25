# Generalized Foundational Embeddings - Project Guide

This repository builds Hiera-based embeddings and lightweight classifiers for diverse tasks.

Implemented experiment tracks:
- `experiments/medmnist_pathmnist`: 2D PathMNIST embedding extraction + linear probe + Optuna search.
- `experiments/MedMNIST3D`: 3D MedMNIST slice-wise embedding extraction + weighted-slice classifier + Optuna search.

## Repository Structure

- `src/embedding/`: Hiera model, preprocessing, and embedding extraction functions.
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

Important defaults:
- `DEVICE = "cuda"`
- `IMAGE_SIZE = 256`
- Weights: `resources/hiera_only.pth`
- Hiera config: `resources/sam2_hiera_t.yaml`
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

Expected output layout:
- `outputs/embeddings/3dMedMNIST/<dataset>/train/*.npz`
- `outputs/embeddings/3dMedMNIST/<dataset>/val/*.npz`
- `outputs/embeddings/3dMedMNIST/<dataset>/test/*.npz`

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
- 3D adapters return volumes and labels, then preprocessing handles normalization, axis handling, resize, and ImageNet normalization before Hiera inference.

## Model and Embedding Details

- Backbone features come from Hiera loaded from local checkpoint + YAML config.
- Embedding extraction uses the final Hiera stage with global average pooling.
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
