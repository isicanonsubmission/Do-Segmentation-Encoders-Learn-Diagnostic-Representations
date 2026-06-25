from abc import ABC, abstractmethod
from dataclasses import dataclass
from collections import OrderedDict
from typing import Any, Dict, Union
import torch
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path
import json
from time import perf_counter
from src.utils.shard_io import infer_archive_format, iter_embedding_samples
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


class ShardedEmbeddingDataset(Dataset):
    def __init__(
        self,
        dir_path: str | Path,
        dtype: torch.dtype = torch.float32,
        target_dtype: torch.dtype = torch.long,
        cache_shards: int = 2,
    ):
        self.dir_path = Path(dir_path)
        manifest_path = self.dir_path / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"No manifest.json found in: {self.dir_path}")

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        self.samples = manifest["samples"]
        self.shards = manifest["shards"]
        self.dtype = dtype
        self.target_dtype = target_dtype
        self.cache_shards = max(int(cache_shards), 1)
        self._shard_cache: OrderedDict[Path, tuple[np.ndarray, np.ndarray]] = OrderedDict()

        if not self.samples:
            raise FileNotFoundError(f"No samples declared in manifest: {manifest_path}")

    def __len__(self):
        return len(self.samples)

    def _read_sample_arrays(self, idx: int):
        sample = self.samples[idx]
        shard_info = self.shards[sample["shard"]]
        shard_path = self.dir_path / shard_info["path"]

        cached = self._shard_cache.get(shard_path)
        if cached is None:
            with np.load(shard_path, allow_pickle=False) as d:
                X_all = d["X"]
                y_all = d["y"]
            self._shard_cache[shard_path] = (X_all, y_all)
            self._shard_cache.move_to_end(shard_path)
            while len(self._shard_cache) > self.cache_shards:
                self._shard_cache.popitem(last=False)
        else:
            self._shard_cache.move_to_end(shard_path)
            X_all, y_all = cached

        offset = sample["offset"]
        return X_all[offset], y_all[offset]

    def __getitem__(self, idx):
        X_np, y_np = self._read_sample_arrays(idx)
        X = torch.from_numpy(np.asarray(X_np)).to(self.dtype)
        y_arr = np.asarray(y_np)
        if y_arr.ndim == 0 or (y_arr.ndim == 1 and y_arr.size == 1):
            y = torch.tensor(int(y_arr.item()) if y_arr.ndim > 0 else int(y_arr), dtype=self.target_dtype)
        else:
            y = torch.tensor(y_arr.astype(np.float32), dtype=torch.float32)
        return X, y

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
        cache_shards: int = 2,
    ):
        self.dir_path = Path(dir_path)
        self.dtype = dtype
        self.cache_shards = max(int(cache_shards), 1)
        self._shard_cache: OrderedDict[Path, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = OrderedDict()

        self.format = "per_file"
        self.files = []
        self.samples = None
        self.shards = None

        manifest_path = self.dir_path / "manifest.json"
        if manifest_path.exists():
            self.format = "sharded"
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)

            self.samples = manifest["samples"]
            self.shards = manifest["shards"]
            if not self.samples:
                raise FileNotFoundError(f"No samples declared in manifest: {manifest_path}")

            first = self._read_sharded_sample(0)
            X0 = first["X"]
            y0 = np.asarray(first["y"])
        else:
            self.files = sorted(self.dir_path.glob("*.npz"))
            if not self.files:
                raise FileNotFoundError(f"No .npz files found in: {self.dir_path}")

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
        if self.format == "sharded":
            for idx in range(min(sanity_check_first_n, len(self.samples))):
                Xi = self._read_sharded_sample(idx)["X"]
                if Xi.shape != (self.num_slices, self.embed_dim):
                    raise ValueError(
                        f"Mismatch in sharded sample {idx}: got {Xi.shape}, expected {(self.num_slices, self.embed_dim)}"
                    )
        else:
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
            for idx in range(len(self)):
                yi = np.asarray(self._read_sample_arrays(idx)["y"])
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
            for idx in range(len(self)):
                yi = np.asarray(self._read_sample_arrays(idx)["y"], dtype=np.int64)
                counts += yi
            self.class_counts = counts

    @property
    def is_multilabel(self) -> bool:
        return self.task == "multilabel"

    def __len__(self) -> int:
        if self.format == "sharded":
            return len(self.samples)
        return len(self.files)

    def _read_sharded_sample(self, idx: int):
        sample = self.samples[idx]
        shard_info = self.shards[sample["shard"]]
        shard_path = self.dir_path / shard_info["path"]

        cached = self._shard_cache.get(shard_path)
        if cached is None:
            with np.load(shard_path, allow_pickle=False) as d:
                X_all = d["X"]
                y_all = d["y"]
                uid_all = d["uid"] if "uid" in d.files else None

            self._shard_cache[shard_path] = (X_all, y_all, uid_all)
            self._shard_cache.move_to_end(shard_path)
            while len(self._shard_cache) > self.cache_shards:
                self._shard_cache.popitem(last=False)
        else:
            self._shard_cache.move_to_end(shard_path)
            X_all, y_all, uid_all = cached

        offset = sample["offset"]
        out = {
            "X": X_all[offset],
            "y": y_all[offset],
        }
        if uid_all is not None:
            out["uid"] = uid_all[offset]
        return out

    def _read_sample_arrays(self, idx: int):
        if self.format == "sharded":
            return self._read_sharded_sample(idx)

        path = self.files[idx]
        with np.load(path, allow_pickle=False) as d:
            return {
                "X": d["X"],
                "y": np.asarray(d["y"]),
            }

    def __getitem__(self, idx: int):
        arrays = self._read_sample_arrays(idx)
        X_np = arrays["X"]
        y_np = np.asarray(arrays["y"])

        X = torch.from_numpy(X_np).to(self.dtype)

        if self.task == "multiclass":
            y = torch.tensor(int(y_np.item()) if y_np.ndim > 0 else int(y_np), dtype=torch.long)
        else:
            y = torch.tensor(y_np.astype(np.float32), dtype=torch.float32)

        return X, y
    
class InMemoryFixedDepthEmbeddingDataset(Dataset):
    def __init__(self, X, y, *, num_outputs: int | None = None):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        if X.ndim != 3:
            raise ValueError(f"Expected X to have shape (N, S, C), got {X.shape}")

        self.X = torch.from_numpy(X).to(torch.float32)
        self.num_slices = int(X.shape[1])
        self.embed_dim = int(X.shape[2])

        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]

        if y.ndim == 1:
            self.task = "multiclass"
            labels = y.astype(np.int64)
            inferred_outputs = int(labels.max()) + 1 if labels.size else 0
            self.num_outputs = int(num_outputs or inferred_outputs)
            self.class_counts = np.bincount(labels, minlength=self.num_outputs)
            self.y = torch.from_numpy(labels).to(torch.long)
        elif y.ndim == 2:
            self.task = "multilabel"
            labels = y.astype(np.float32)
            self.num_outputs = int(num_outputs or labels.shape[1])
            self.class_counts = labels.astype(np.int64).sum(axis=0)
            self.y = torch.from_numpy(labels).to(torch.float32)
        else:
            raise ValueError(f"Unsupported y shape: {y.shape}")

    @property
    def is_multilabel(self) -> bool:
        return self.task == "multilabel"

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def load_embeddings(path: str | Path, *, deduplicate: bool = True):
    path = Path(path)
    archive_format = infer_archive_format(path)
    start = perf_counter()

    Xs = []
    ys = []
    seen_uids = set()
    duplicate_count = 0

    for sample in iter_embedding_samples(path):
        uid = sample["uid"]
        if deduplicate and uid in seen_uids:
            duplicate_count += 1
            continue
        seen_uids.add(uid)
        Xs.append(np.asarray(sample["X"], dtype=np.float32))
        ys.append(np.asarray(sample["y"]))

    X = np.stack(Xs, axis=0)
    y = np.stack(ys, axis=0)
    dataset = EmbeddingDataset(X, y)
    elapsed = perf_counter() - start
    print(
        f"Loaded {path} ({archive_format}) into RAM: "
        f"X={X.shape}, y={y.shape}, duplicates_skipped={duplicate_count}, time={elapsed:.2f}s"
    )
    return dataset, y, int(X.shape[1])

def load_3d_embeddings(path: str | Path, *, deduplicate: bool = True, num_outputs: int | None = None):
    path = Path(path)
    archive_format = infer_archive_format(path)
    start = perf_counter()

    Xs = []
    ys = []
    seen_uids = set()
    duplicate_count = 0
    for sample in iter_embedding_samples(path):
        uid = sample["uid"]
        if deduplicate and uid in seen_uids:
            duplicate_count += 1
            continue
        seen_uids.add(uid)
        Xs.append(np.asarray(sample["X"], dtype=np.float32))
        ys.append(np.asarray(sample["y"]))

    X = np.stack(Xs, axis=0)
    y = np.stack(ys, axis=0)
    dataset = InMemoryFixedDepthEmbeddingDataset(X, y, num_outputs=num_outputs)
    elapsed = perf_counter() - start
    print(
        f"Loaded {path} ({archive_format}) into RAM: "
        f"X={X.shape}, y={y.shape}, duplicates_skipped={duplicate_count}, time={elapsed:.2f}s"
    )
    return dataset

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
