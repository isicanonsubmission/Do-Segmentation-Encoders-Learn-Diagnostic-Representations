import csv
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from torchvision import transforms

from src.data.base import HieraDataset, Sample


SPLIT_FILE_NAMES = {
    "train": "train_indexes.csv",
    "val": "valid_indexes.csv",
    "valid": "valid_indexes.csv",
    "test": "test_indexes.csv",
}

IMAGE_KIND_ALIASES = {
    "derm": "derm",
    "dermoscopic": "derm",
    "clinic": "clinic",
    "clinical": "clinic",
}

NUMERIC_TARGETS = {"case_num", "seven_point_score"}


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _read_split_indices(path: Path) -> list[int]:
    rows = _read_csv_rows(path)
    if not rows or "indexes" not in rows[0]:
        raise ValueError(f"Expected an 'indexes' column in {path}")
    return [int(row["indexes"]) for row in rows]


def _as_int_if_possible(value: str) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def build_label_map(root: str | Path, target: str) -> dict[str, int]:
    root = Path(root)
    rows = _read_csv_rows(root / "meta" / "meta.csv")
    values = sorted({row[target] for row in rows if row.get(target, "") != ""})
    return {value: index for index, value in enumerate(values)}


class Derm7ptAdapter(HieraDataset):
    """
    Dataset adapter for the 7-point criteria skin lesion dataset.

    The bundled split CSVs contain 0-based row indexes into meta/meta.csv.
    Each row has both clinical and dermoscopic image paths; image_kind selects
    which one is exposed as a 2D sample for embedding generation.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        *,
        image_kind: str = "derm",
        target: str = "diagnosis",
        label_map: dict[str, int] | None = None,
        image_size: int | tuple[int, int] | None = None,
        transform: Any | None = None,
    ):
        self.root = Path(root)
        self.dataset_name = "derm7pt"
        self.split = split
        self.target = target
        self.image_kind = IMAGE_KIND_ALIASES.get(image_kind.lower(), image_kind.lower())
        self.image_size = image_size
        self.transform = transform or self._build_transform(image_size)

        if self.image_kind not in {"derm", "clinic"}:
            raise ValueError("image_kind must be one of: derm, dermoscopic, clinic, clinical")

        meta_path = self.root / "meta" / "meta.csv"
        if not meta_path.exists():
            raise FileNotFoundError(f"Derm7pt metadata not found: {meta_path}")

        self.all_rows = _read_csv_rows(meta_path)
        if not self.all_rows:
            raise FileNotFoundError(f"No Derm7pt samples found in: {meta_path}")
        if target not in self.all_rows[0] and target not in {"is_melanoma", "melanoma"}:
            raise ValueError(f"Unknown target {target!r}. Available columns: {sorted(self.all_rows[0])}")

        split_key = split.lower()
        if split_key == "all":
            indices = list(range(len(self.all_rows)))
        else:
            split_file_name = SPLIT_FILE_NAMES.get(split_key)
            if split_file_name is None:
                raise ValueError("split must be one of: train, val, valid, test, all")
            indices = _read_split_indices(self.root / "meta" / split_file_name)

        invalid = [index for index in indices if index < 0 or index >= len(self.all_rows)]
        if invalid:
            raise IndexError(f"Split {split!r} contains invalid Derm7pt row indexes: {invalid[:5]}")

        self.indices = indices
        self.rows = [self.all_rows[index] for index in indices]

        if self._is_binary_melanoma_target:
            self.label_map = {"non_melanoma": 0, "melanoma": 1}
            self.class_names = ["non_melanoma", "melanoma"]
        elif self._is_categorical_target:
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

    @property
    def _is_binary_melanoma_target(self) -> bool:
        return self.target in {"is_melanoma", "melanoma"}

    @property
    def _is_categorical_target(self) -> bool:
        return self.target not in NUMERIC_TARGETS and not self._is_binary_melanoma_target

    def __len__(self) -> int:
        return len(self.rows)

    def uid_for_index(self, index: int) -> str:
        row = self.rows[index]
        case_num = int(row["case_num"])
        return f"{self.dataset_name}:{self.image_kind}:{self.split}:{case_num:04d}"

    def _encode_target(self, row: dict[str, str]) -> int:
        if self._is_binary_melanoma_target:
            return int("melanoma" in row["diagnosis"].lower())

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
        image_rel_path = row[self.image_kind]
        image_path = self.root / "images" / image_rel_path
        if not image_path.exists():
            raise FileNotFoundError(f"Derm7pt image not found: {image_path}")

        with Image.open(image_path) as image:
            original_size = image.size
            x = self.transform(image.convert("RGB"))

        case_num = int(row["case_num"])
        y = np.asarray([self._encode_target(row)], dtype=np.int64)
        uid = self.uid_for_index(index)

        meta = {
            "dataset": self.dataset_name,
            "split": self.split,
            "index": index,
            "source_index": source_index,
            "case_num": case_num,
            "image_kind": self.image_kind,
            "image_path": image_rel_path,
            "original_size": original_size,
            "image_size": tuple(x.shape[-2:]),
            "target": self.target,
            "diagnosis": row["diagnosis"],
            "seven_point_score": int(row["seven_point_score"]),
        }

        return Sample(uid=uid, x=x, y=y, meta=meta)
