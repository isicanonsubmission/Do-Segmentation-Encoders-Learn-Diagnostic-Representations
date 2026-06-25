import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


METADATA_FILE_NAME = "ISIC_2020_Training_GroundTruth.csv"
DUPLICATES_FILE_NAME = "ISIC_2020_Training_Duplicates.csv"
DEFAULT_SPLIT_DIR_NAME = "splits"
SPLIT_FILE_NAMES = {
    "train": "train_indexes.csv",
    "val": "valid_indexes.csv",
    "valid": "valid_indexes.csv",
    "test": "test_indexes.csv",
}
SUMMARY_FILE_NAME = "split_summary.json"


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_split_indices(path: str | Path) -> list[int]:
    rows = read_csv_rows(path)
    if not rows or "indexes" not in rows[0]:
        raise ValueError(f"Expected an 'indexes' column in {path}")
    return [int(row["indexes"]) for row in rows]


def split_dir_for_root(root: str | Path, split_dir: str | Path | None = None) -> Path:
    if split_dir is not None:
        return Path(split_dir)
    return Path(root) / DEFAULT_SPLIT_DIR_NAME


def split_path(root: str | Path, split: str, split_dir: str | Path | None = None) -> Path:
    split_key = split.lower()
    file_name = SPLIT_FILE_NAMES.get(split_key)
    if file_name is None:
        raise ValueError("split must be one of: train, val, valid, test")
    return split_dir_for_root(root, split_dir) / file_name


def _write_split_indices(path: Path, indices: Iterable[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["indexes"])
        writer.writeheader()
        for index in indices:
            writer.writerow({"indexes": int(index)})


def _image_names_with_files(root: Path) -> set[str]:
    names = {path.stem for path in root.glob("ISIC_*.jpg")}
    images_dir = root / "images"
    if images_dir.exists():
        names.update(path.stem for path in images_dir.glob("ISIC_*.jpg"))
    return names


def _binary_target(row: dict[str, str], target_column: str) -> int:
    value = row.get(target_column, "")
    try:
        return int(float(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected binary numeric target in column {target_column!r}, got {value!r}") from exc


def _resolve_counts(total: int, ratios: tuple[float, float, float]) -> dict[str, int]:
    if total < 0:
        raise ValueError("total must be non-negative")
    if len(ratios) != 3:
        raise ValueError("ratios must contain train, val, and test fractions")
    if any(ratio < 0 for ratio in ratios):
        raise ValueError("split ratios must be non-negative")

    ratio_sum = sum(ratios)
    if ratio_sum <= 0:
        raise ValueError("at least one split ratio must be positive")

    raw = [total * ratio / ratio_sum for ratio in ratios]
    counts = [int(value) for value in raw]
    remainder = total - sum(counts)
    order = sorted(range(3), key=lambda index: raw[index] - counts[index], reverse=True)
    for index in order[:remainder]:
        counts[index] += 1
    return dict(zip(("train", "val", "test"), counts))


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def add(self, item: str) -> None:
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0

    def find(self, item: str) -> str:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        self.add(left)
        self.add(right)
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return

        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def _build_groups(
    rows: list[dict[str, str]],
    selected_indices: list[int],
    root: Path,
    *,
    image_column: str,
    patient_column: str,
    target_column: str,
    keep_duplicates_together: bool,
) -> tuple[list[dict], dict]:
    uf = _UnionFind()
    selected_image_names = {rows[index][image_column] for index in selected_indices}
    first_image_by_patient: dict[str, str] = {}

    for index in selected_indices:
        row = rows[index]
        image_name = row[image_column]
        uf.add(image_name)

        patient_id = row.get(patient_column, "").strip()
        if patient_id:
            first_image = first_image_by_patient.setdefault(patient_id, image_name)
            uf.union(first_image, image_name)

    duplicate_pairs_seen = 0
    duplicate_pairs_kept = 0
    duplicates_path = root / DUPLICATES_FILE_NAME
    if keep_duplicates_together and duplicates_path.exists():
        for row in read_csv_rows(duplicates_path):
            duplicate_pairs_seen += 1
            left = row.get("image_name_1", "").strip()
            right = row.get("image_name_2", "").strip()
            if left in selected_image_names and right in selected_image_names:
                uf.union(left, right)
                duplicate_pairs_kept += 1

    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for index in selected_indices:
        image_name = rows[index][image_column]
        grouped_indices[uf.find(image_name)].append(index)

    groups = []
    for indices in grouped_indices.values():
        positives = sum(_binary_target(rows[index], target_column) for index in indices)
        patients = {rows[index].get(patient_column, "").strip() for index in indices}
        groups.append(
            {
                "indices": indices,
                "size": len(indices),
                "positives": positives,
                "patients": len({patient for patient in patients if patient}),
            }
        )

    return groups, {
        "duplicate_pairs_seen": duplicate_pairs_seen,
        "duplicate_pairs_kept": duplicate_pairs_kept,
        "num_groups": len(groups),
        "largest_group_size": max((group["size"] for group in groups), default=0),
    }


def _assign_groups(
    groups: list[dict],
    ratios: tuple[float, float, float],
    *,
    seed: int,
) -> dict[str, list[int]]:
    split_names = ("train", "val", "test")
    total = sum(group["size"] for group in groups)
    positives = sum(group["positives"] for group in groups)
    desired_total = _resolve_counts(total, ratios)
    desired_positive = _resolve_counts(positives, ratios)

    rng = random.Random(seed)
    shuffled_groups = list(groups)
    rng.shuffle(shuffled_groups)
    shuffled_groups.sort(
        key=lambda group: (group["positives"] > 0, group["positives"], group["size"]),
        reverse=True,
    )

    assignments = {split: [] for split in split_names}
    total_by_split = Counter({split: 0 for split in split_names})
    positive_by_split = Counter({split: 0 for split in split_names})

    def score(candidate_split: str, group: dict) -> tuple[float, int]:
        score_value = 0.0
        for split in split_names:
            candidate_total = total_by_split[split]
            candidate_positive = positive_by_split[split]
            if split == candidate_split:
                candidate_total += group["size"]
                candidate_positive += group["positives"]

            total_target = max(desired_total[split], 1)
            positive_target = max(desired_positive[split], 1)
            total_error = (candidate_total - desired_total[split]) / total_target
            positive_error = (candidate_positive - desired_positive[split]) / positive_target

            score_value += total_error * total_error
            score_value += 8.0 * positive_error * positive_error
            if candidate_total > desired_total[split]:
                score_value += 4.0 * ((candidate_total - desired_total[split]) / total_target) ** 2
            if candidate_positive > desired_positive[split]:
                score_value += 16.0 * ((candidate_positive - desired_positive[split]) / positive_target) ** 2

        return score_value, total_by_split[candidate_split]

    for group in shuffled_groups:
        split = min(split_names, key=lambda candidate: score(candidate, group))
        assignments[split].extend(group["indices"])
        total_by_split[split] += group["size"]
        positive_by_split[split] += group["positives"]

    return {split: sorted(indices) for split, indices in assignments.items()}


def summarize_splits(
    root: str | Path,
    *,
    split_dir: str | Path | None = None,
    target_column: str = "target",
    image_column: str = "image_name",
) -> dict:
    root = Path(root)
    rows = read_csv_rows(root / METADATA_FILE_NAME)
    summary = {
        "metadata_file": METADATA_FILE_NAME,
        "split_dir": str(split_dir_for_root(root, split_dir)),
        "splits": {},
    }
    for split in ("train", "val", "test"):
        path = split_path(root, split, split_dir)
        indices = read_split_indices(path)
        targets = [_binary_target(rows[index], target_column) for index in indices]
        summary["splits"][split] = {
            "rows": len(indices),
            "class_counts": {str(label): count for label, count in sorted(Counter(targets).items())},
            "positives": int(sum(targets)),
            "images": [rows[index][image_column] for index in indices[:3]],
        }
    return summary


def create_grouped_stratified_splits(
    root: str | Path,
    *,
    split_dir: str | Path | None = None,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    target_column: str = "target",
    image_column: str = "image_name",
    patient_column: str = "patient_id",
    require_images: bool = True,
    keep_duplicates_together: bool = True,
    overwrite: bool = False,
) -> dict:
    root = Path(root)
    out_dir = split_dir_for_root(root, split_dir)
    split_paths = {split: split_path(root, split, out_dir) for split in ("train", "val", "test")}
    summary_path = out_dir / SUMMARY_FILE_NAME

    if not overwrite and all(path.exists() for path in split_paths.values()):
        if summary_path.exists():
            with open(summary_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return summarize_splits(root, split_dir=out_dir, target_column=target_column, image_column=image_column)

    metadata_path = root / METADATA_FILE_NAME
    if not metadata_path.exists():
        raise FileNotFoundError(f"ISIC 2020 metadata not found: {metadata_path}")

    rows = read_csv_rows(metadata_path)
    if not rows:
        raise FileNotFoundError(f"No ISIC 2020 samples found in: {metadata_path}")

    available_images = _image_names_with_files(root) if require_images else None
    selected_indices = []
    missing_images = 0
    for index, row in enumerate(rows):
        image_name = row.get(image_column, "")
        if not image_name:
            continue
        if available_images is not None and image_name not in available_images:
            missing_images += 1
            continue
        selected_indices.append(index)

    if not selected_indices:
        raise FileNotFoundError(f"No ISIC 2020 image rows available under: {root}")

    groups, grouping_summary = _build_groups(
        rows,
        selected_indices,
        root,
        image_column=image_column,
        patient_column=patient_column,
        target_column=target_column,
        keep_duplicates_together=keep_duplicates_together,
    )
    assignments = _assign_groups(groups, ratios, seed=seed)

    for split, indices in assignments.items():
        _write_split_indices(split_paths[split], indices)

    total_targets = [_binary_target(rows[index], target_column) for index in selected_indices]
    summary = {
        "dataset": "isic2020",
        "metadata_file": METADATA_FILE_NAME,
        "duplicates_file": DUPLICATES_FILE_NAME,
        "split_dir": str(out_dir),
        "seed": seed,
        "ratios": {
            "train": ratios[0],
            "val": ratios[1],
            "test": ratios[2],
        },
        "target_column": target_column,
        "image_column": image_column,
        "patient_column": patient_column,
        "require_images": require_images,
        "keep_duplicates_together": keep_duplicates_together,
        "source_rows": len(rows),
        "selected_rows": len(selected_indices),
        "missing_images": missing_images,
        "source_class_counts": {str(label): count for label, count in sorted(Counter(total_targets).items())},
        "grouping": grouping_summary,
        "splits": {},
    }
    for split, indices in assignments.items():
        targets = [_binary_target(rows[index], target_column) for index in indices]
        patients = {rows[index].get(patient_column, "").strip() for index in indices}
        summary["splits"][split] = {
            "rows": len(indices),
            "class_counts": {str(label): count for label, count in sorted(Counter(targets).items())},
            "positives": int(sum(targets)),
            "patient_count": len({patient for patient in patients if patient}),
            "path": str(split_paths[split]),
        }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
