from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Union
import torch
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path

@dataclass
class Sample:
    uid: str                    # identifier
    x: Union[np.ndarray, Any]  # image or volume (H,W,C) or (D,H,W)
    y: Any                      # label
    meta: Dict[str, Any]        # metadata: spacing, step, modality, site, etc.


class HieraDataset(Dataset, ABC):
    # dataset adapter to fit into embedding generator

    @abstractmethod
    def __len__(self) -> int: ...
        # Return number of images/volumes

    @abstractmethod
    def __getitem__(self, index: int) -> Sample: ...
        # Return image at index (could be different to the image with uid==index)

    @property # Like an attribute in object oriented programming
    @abstractmethod
    def is3d(self) -> bool: ...
        # Is the dataset 3D?


class EmbeddingDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).to(torch.float32)
        self.y = torch.from_numpy(y).squeeze().to(torch.long)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class FixedDepthEmbeddingDataset(Dataset):
    """
    Expects one .npz per sample with:
      - X: (S, C) embedding tensor
      - y: scalar class index, or multilabel vector (K,)
    """

    def __init__(
        self,
        dir_path: str | Path,
        dtype: torch.dtype = torch.float32,
        sanity_check_first_n: int = 64,
        infer_num_classes: bool = True,
    ):
        self.dir_path = Path(dir_path)
        self.files = sorted(self.dir_path.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No .npz files found in: {self.dir_path}")

        self.dtype = dtype

        # Read first sample to infer structure
        with np.load(self.files[0], allow_pickle=False) as d0:
            X0 = d0["X"]
            y0 = np.asarray(d0["y"])

        if X0.ndim != 2:
            raise ValueError(f"Expected X to have shape (S, C), got {X0.shape}")

        self.num_slices = int(X0.shape[0])
        self.embed_dim = int(X0.shape[1])

        if y0.ndim == 0 or (y0.ndim == 1 and y0.size == 1):
            self.task = "multiclass"
            self.num_outputs = None  # inferred below if requested
        elif y0.ndim == 1:
            self.task = "multilabel"
            self.num_outputs = int(y0.shape[0])
        else:
            raise ValueError(f"Unsupported y shape: {y0.shape}")

        # Optional shape sanity check
        for p in self.files[: min(sanity_check_first_n, len(self.files))]:
            with np.load(p, allow_pickle=False) as d:
                Xi = d["X"]
            if Xi.shape != (self.num_slices, self.embed_dim):
                raise ValueError(
                    f"Mismatch in {p}: got {Xi.shape}, expected {(self.num_slices, self.embed_dim)}"
                )

        # Infer class count for multiclass tasks from the split
        self.class_counts = None
        if self.task == "multiclass" and infer_num_classes:
            labels = []
            for p in self.files:
                with np.load(p, allow_pickle=False) as d:
                    yi = np.asarray(d["y"])
                yi = int(yi.item()) if yi.ndim > 0 else int(yi)
                labels.append(yi)

            labels = np.asarray(labels, dtype=np.int64)
            if labels.min() < 0:
                raise ValueError("Class labels must be non-negative integers.")

            self.num_outputs = int(labels.max()) + 1
            self.class_counts = np.bincount(labels, minlength=self.num_outputs)

        elif self.task == "multilabel":
            # useful for building pos_weight later
            counts = np.zeros(self.num_outputs, dtype=np.int64)
            for p in self.files:
                with np.load(p, allow_pickle=False) as d:
                    yi = np.asarray(d["y"], dtype=np.int64)
                counts += yi
            self.class_counts = counts

    @property
    def is_multilabel(self) -> bool:
        return self.task == "multilabel"

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        path = self.files[idx]
        with np.load(path, allow_pickle=False) as d:
            X_np = d["X"]
            y_np = np.asarray(d["y"])

        X = torch.from_numpy(X_np).to(self.dtype)

        if self.task == "multiclass":
            y = torch.tensor(int(y_np.item()) if y_np.ndim > 0 else int(y_np), dtype=torch.long)
        else:
            y = torch.tensor(y_np.astype(np.float32), dtype=torch.float32)

        return X, y
    