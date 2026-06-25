from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from src.data.base import HieraDataset, Sample
from src.data.isic2020_splits import (
    METADATA_FILE_NAME,
    create_grouped_stratified_splits,
    read_csv_rows,
    read_split_indices,
    split_dir_for_root,
    split_path,
)


DEFAULT_CLASS_NAMES = ["benign", "malignant"]
DEFAULT_LABEL_MAP = {"benign": 0, "malignant": 1}
NUMERIC_TARGETS = {"target"}


def _as_int_if_possible(value: str) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _as_float_if_possible(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clean_optional(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value or None


def build_label_map(root: str | Path, target: str) -> dict[str, int]:
    rows = read_csv_rows(Path(root) / METADATA_FILE_NAME)
    values = sorted({row[target] for row in rows if row.get(target, "") != ""})
    return {value: index for index, value in enumerate(values)}


def find_image_path(root: str | Path, image_name: str) -> Path:
    root = Path(root)
    candidates = [
        root / f"{image_name}.jpg",
        root / "images" / f"{image_name}.jpg",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


class Isic2020Adapter(HieraDataset):
    """
    Dataset adapter for ISIC 2020 Challenge dermoscopic images.

    Split CSVs contain 0-based row indexes into
    ISIC_2020_Training_GroundTruth.csv, matching the Derm7pt adapter pattern.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        *,
        target: str = "target",
        label_map: dict[str, int] | None = None,
        image_size: int | tuple[int, int] | None = None,
        transform: Any | None = None,
        split_dir: str | Path | None = None,
        require_split_files: bool = True,
    ):
        self.root = Path(root)
        self.dataset_name = "isic2020"
        self.split = split
        self.target = target
        self.image_size = image_size
        self.transform = transform or self._build_transform(image_size)
        self.split_dir = split_dir_for_root(self.root, split_dir)

        metadata_path = self.root / METADATA_FILE_NAME
        if not metadata_path.exists():
            raise FileNotFoundError(f"ISIC 2020 metadata not found: {metadata_path}")

        self.all_rows = read_csv_rows(metadata_path)
        if not self.all_rows:
            raise FileNotFoundError(f"No ISIC 2020 samples found in: {metadata_path}")
        if target not in self.all_rows[0]:
            raise ValueError(f"Unknown target {target!r}. Available columns: {sorted(self.all_rows[0])}")

        split_key = split.lower()
        if split_key == "all":
            indices = list(range(len(self.all_rows)))
        else:
            if split_key == "valid":
                split_key = "val"
            if split_key not in {"train", "val", "test"}:
                raise ValueError("split must be one of: train, val, valid, test, all")
            split_file_path = split_path(self.root, split_key, self.split_dir)
            if not split_file_path.exists() and not require_split_files:
                create_grouped_stratified_splits(self.root, split_dir=self.split_dir)
            indices = read_split_indices(split_file_path)

        invalid = [index for index in indices if index < 0 or index >= len(self.all_rows)]
        if invalid:
            raise IndexError(f"Split {split!r} contains invalid ISIC 2020 row indexes: {invalid[:5]}")

        self.indices = indices
        self.rows = [self.all_rows[index] for index in indices]

        if target in {"target", "benign_malignant"}:
            self.label_map = DEFAULT_LABEL_MAP
            self.class_names = DEFAULT_CLASS_NAMES
        elif target not in NUMERIC_TARGETS:
            self.label_map = label_map or build_label_map(self.root, target)
            self.class_names = [label for label, _ in sorted(self.label_map.items(), key=lambda item: item[1])]
        else:
            self.label_map = None
            self.class_names = None

    @staticmethod
    def _build_transform(image_size: int | tuple[int, int] | None):
        if image_size is None:
            return transforms.ToTensor()

        if isinstance(image_size, int):
            size = (image_size, image_size)
        else:
            size = tuple(image_size)

        return transforms.Compose(
            [
                transforms.Resize(
                    size,
                    interpolation=transforms.InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                transforms.ToTensor(),
            ]
        )

    @property
    def is3d(self) -> bool:
        return False

    def __len__(self) -> int:
        return len(self.rows)

    def uid_for_index(self, index: int) -> str:
        row = self.rows[index]
        return f"{self.dataset_name}:{self.split}:{row['image_name']}"

    def _encode_target(self, row: dict[str, str]) -> int:
        if self.target == "target":
            value = _as_int_if_possible(row["target"])
            if value is None:
                raise ValueError(f"Invalid ISIC 2020 target value: {row['target']!r}")
            return value

        if self.target == "benign_malignant":
            return DEFAULT_LABEL_MAP[row["benign_malignant"]]

        value = row[self.target]
        numeric_value = _as_int_if_possible(value)
        if self.target in NUMERIC_TARGETS and numeric_value is not None:
            return numeric_value

        if self.label_map is None:
            raise RuntimeError(f"No label map available for categorical target {self.target!r}")
        return self.label_map[value]

    def __getitem__(self, index: int) -> Sample:
        row = self.rows[index]
        source_index = self.indices[index]
        image_name = row["image_name"]
        image_path = find_image_path(self.root, image_name)
        if not image_path.exists():
            raise FileNotFoundError(f"ISIC 2020 image not found: {image_path}")

        with Image.open(image_path) as image:
            original_size = image.size
            x = self.transform(image.convert("RGB"))

        y = np.asarray([self._encode_target(row)], dtype=np.int64)
        uid = self.uid_for_index(index)

        meta = {
            "dataset": self.dataset_name,
            "split": self.split,
            "index": index,
            "source_index": source_index,
            "image_name": image_name,
            "image_path": str(image_path.relative_to(self.root)),
            "original_size": original_size,
            "image_size": tuple(x.shape[-2:]),
            "target": self.target,
            "patient_id": _clean_optional(row.get("patient_id")),
            "sex": _clean_optional(row.get("sex")),
            "age_approx": _as_float_if_possible(row.get("age_approx", "")),
            "anatom_site_general_challenge": _clean_optional(row.get("anatom_site_general_challenge")),
            "diagnosis": _clean_optional(row.get("diagnosis")),
            "benign_malignant": _clean_optional(row.get("benign_malignant")),
        }

        return Sample(uid=uid, x=x, y=y, meta=meta)


def make_isic2020_datasets(
    root: str | Path,
    *,
    target: str = "target",
    image_size: int | tuple[int, int] | None = None,
    split_dir: str | Path | None = None,
) -> tuple[Isic2020Adapter, Isic2020Adapter, Isic2020Adapter]:
    train_ds = Isic2020Adapter(root, "train", target=target, image_size=image_size, split_dir=split_dir)
    val_ds = Isic2020Adapter(
        root,
        "val",
        target=target,
        label_map=train_ds.label_map,
        image_size=image_size,
        split_dir=split_dir,
    )
    test_ds = Isic2020Adapter(
        root,
        "test",
        target=target,
        label_map=train_ds.label_map,
        image_size=image_size,
        split_dir=split_dir,
    )
    return train_ds, val_ds, test_ds


def collate_isic2020_samples(batch: list[Sample]):
    x = torch.stack([sample.x for sample in batch], dim=0)
    y = torch.as_tensor(np.stack([np.asarray(sample.y) for sample in batch]))
    uids = [sample.uid for sample in batch]
    metas = [sample.meta for sample in batch]
    return x, y, uids, metas


def make_isic2020_dataloaders(
    root: str | Path,
    *,
    batch_size: int,
    target: str = "target",
    image_size: int | tuple[int, int] | None = None,
    split_dir: str | Path | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    prefetch_factor: int | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_ds, val_ds, test_ds = make_isic2020_datasets(
        root,
        target=target,
        image_size=image_size,
        split_dir=split_dir,
    )
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = persistent_workers
        if prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = prefetch_factor
    loader_kwargs["collate_fn"] = collate_isic2020_samples

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader
