from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Union
import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd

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

@dataclass
class CategoryEncoder:
    """
    Simple categorical encoder mapping strings -> int codes.
    Unknowns go to a reserved code (default 0).
    """
    mapping: Dict[str, int]
    unknown_code: int = 0

    @classmethod
    def from_series(cls, s: pd.Series, unknown_code: int = 0) -> "CategoryEncoder":
        # Reserve unknown_code; start actual categories at 1 to keep 0 for unknown.
        unique = (
            s.dropna()
             .astype(str)
             .unique()
             .tolist()
        )
        mapping = {val: i + 1 for i, val in enumerate(sorted(unique))}
        return cls(mapping=mapping, unknown_code=unknown_code)

    def encode(self, v) -> int:
        if pd.isna(v):
            return self.unknown_code
        return self.mapping.get(str(v), self.unknown_code)
