import json
import os
from pathlib import Path
import shutil
from typing import Iterator

import numpy as np


class EmbeddingShardWriter:
    def __init__(self, outdir: str | Path, shard_size: int = 256):
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.shard_size = int(shard_size)
        if self.shard_size <= 0:
            raise ValueError("shard_size must be a positive integer")

        self._buffer_X = []
        self._buffer_y = []
        self._buffer_uid = []
        self._samples = []
        self._shards = []
        self._shard_idx = 0
        self._sample_shape = None

        manifest_path = self.outdir / "manifest.json"
        if manifest_path.exists():
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            self._samples = list(manifest.get("samples", []))
            self._shards = list(manifest.get("shards", []))
            self._shard_idx = len(self._shards)
            self._sample_shape = manifest.get("sample_shape")

    def add(self, uid, X, y):
        X = np.asarray(X, dtype=np.float32)
        if self._sample_shape is None:
            self._sample_shape = list(X.shape)
        self._buffer_X.append(X)
        self._buffer_y.append(np.asarray(y))
        self._buffer_uid.append(str(uid))

        if len(self._buffer_X) >= self.shard_size:
            self._flush()

    def _flush(self):
        if not self._buffer_X:
            return

        shard_name = f"shard_{self._shard_idx:05d}.npz"
        shard_path = self.outdir / shard_name

        X = np.stack(self._buffer_X, axis=0)
        y = np.stack(self._buffer_y, axis=0)
        uid = np.asarray(self._buffer_uid)

        with open(shard_path, "wb") as f:
            np.savez(f, X=X, y=y, uid=uid)

        shard_id = len(self._shards)
        self._shards.append(
            {
                "path": shard_name,
                "num_samples": int(X.shape[0]),
            }
        )
        for offset, sample_uid in enumerate(self._buffer_uid):
            self._samples.append({"uid": sample_uid, "shard": shard_id, "offset": offset})

        self._buffer_X.clear()
        self._buffer_y.clear()
        self._buffer_uid.clear()
        self._shard_idx += 1

    def close(self):
        self._flush()
        manifest_path = self.outdir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "format": "gfe_sharded_v1",
                    "sample_shape": self._sample_shape,
                    "shards": self._shards,
                    "samples": self._samples,
                },
                f,
            )


def infer_archive_format(path: str | Path) -> str:
    path = Path(path)
    if path.is_file():
        return "single_npz"

    manifest_path = path / "manifest.json"
    if manifest_path.exists():
        return "sharded_dir"

    if any(path.glob("*.npz")):
        return "per_file_dir"

    raise FileNotFoundError(f"Could not determine embedding format from: {path}")


def _extract_sample_from_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        files = set(d.files)
        if "X" in files:
            X = d["X"]
        elif "x" in files:
            X = d["x"]
        else:
            raise KeyError(f"Expected 'X' or 'x' array in {path}")

        y = np.asarray(-1 if "y" not in files else d["y"])
        uid = str(d["uid"].item()) if "uid" in files and np.asarray(d["uid"]).ndim == 0 else None
        if uid is None and "uid" in files:
            uid = str(np.asarray(d["uid"])[0])
        if uid is None:
            uid = path.stem

    return {
        "uid": uid,
        "X": np.asarray(X, dtype=np.float32),
        "y": np.asarray(y),
    }


def iter_embedding_samples(path: str | Path) -> Iterator[dict]:
    path = Path(path)
    archive_format = infer_archive_format(path)

    if archive_format == "single_npz":
        with np.load(path, allow_pickle=False) as d:
            X_all = d["X"]
            y_all = d["y"] if "y" in d.files else None
            uid_all = d["uid"] if "uid" in d.files else None

            for index in range(X_all.shape[0]):
                uid = str(uid_all[index]) if uid_all is not None else f"{path.stem}:{index:06d}"
                y = np.asarray(-1 if y_all is None else y_all[index])
                yield {
                    "uid": uid,
                    "X": np.asarray(X_all[index], dtype=np.float32),
                    "y": y,
                }
        return

    if archive_format == "per_file_dir":
        for sample_path in sorted(path.glob("*.npz")):
            yield _extract_sample_from_npz(sample_path)
        return

    manifest_path = path / "manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    samples_by_shard = {shard_id: [] for shard_id in range(len(manifest["shards"]))}
    for sample in manifest["samples"]:
        samples_by_shard[int(sample["shard"])].append(sample)

    for shard_id, shard in enumerate(manifest["shards"]):
        shard_path = path / shard["path"]
        samples_in_shard = samples_by_shard[shard_id]
        with np.load(shard_path, allow_pickle=False) as d:
            X_all = d["X"]
            y_all = d["y"]
            uid_all = d["uid"] if "uid" in d.files else None

            for sample in samples_in_shard:
                offset = int(sample["offset"])
                uid = str(uid_all[offset]) if uid_all is not None else str(sample["uid"])
                yield {
                    "uid": uid,
                    "X": np.asarray(X_all[offset], dtype=np.float32),
                    "y": np.asarray(y_all[offset]),
                }


def estimate_sample_nbytes(sample: dict) -> int:
    total = 0
    total += np.asarray(sample["X"]).nbytes
    total += np.asarray(sample["y"]).nbytes
    total += np.asarray(sample["uid"]).nbytes
    return int(total)


def format_bytes(num_bytes: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def read_available_memory_bytes() -> int:
    try:
        import psutil  # type: ignore

        return int(psutil.virtual_memory().available)
    except Exception:
        pass

    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.exists():
        with open(meminfo_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    return int(parts[1]) * 1024

    if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_AVPHYS_PAGES" in os.sysconf_names:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES"))

    raise RuntimeError("Could not determine available system memory on this machine.")


def estimate_safe_shard_size(
    input_path: str | Path,
    *,
    sample_count: int = 256,
    safety_fraction: float = 0.4,
    cache_shards: int = 2,
    num_workers: int = 0,
    overhead_factor: float = 1.3,
) -> dict:
    if sample_count <= 0:
        raise ValueError("sample_count must be a positive integer")
    if not 0 < safety_fraction <= 1:
        raise ValueError("safety_fraction must be in the interval (0, 1]")
    if cache_shards <= 0:
        raise ValueError("cache_shards must be a positive integer")
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative")
    if overhead_factor < 1.0:
        raise ValueError("overhead_factor must be at least 1.0")

    input_path = Path(input_path)
    input_format = infer_archive_format(input_path)
    samples_seen = 0
    total_sample_bytes = 0

    for sample in iter_embedding_samples(input_path):
        total_sample_bytes += estimate_sample_nbytes(sample)
        samples_seen += 1
        if samples_seen >= sample_count:
            break

    if samples_seen == 0:
        raise RuntimeError(f"No embeddings found in {input_path}")

    average_sample_bytes = total_sample_bytes / samples_seen
    available_memory = read_available_memory_bytes()
    allowed_budget = available_memory * safety_fraction
    worker_copies = max(1, num_workers)
    loaded_shards_in_memory = worker_copies * cache_shards

    recommended = int(
        allowed_budget / (average_sample_bytes * loaded_shards_in_memory * overhead_factor)
    )
    optimistic = int(allowed_budget / average_sample_bytes)

    return {
        "input": input_path,
        "format": input_format,
        "samples_seen": samples_seen,
        "average_sample_bytes": average_sample_bytes,
        "available_memory_bytes": available_memory,
        "allowed_budget_bytes": allowed_budget,
        "loaded_shards_in_memory": loaded_shards_in_memory,
        "overhead_factor": overhead_factor,
        "recommended_max_embeddings_per_shard": max(1, recommended),
        "theoretical_one_shard_upper_bound": max(1, optimistic),
    }


def repack_embeddings(
    input_path: str | Path,
    output_path: str | Path,
    *,
    shard_size: int,
    overwrite: bool = False,
    limit: int | None = None,
    progress_every: int = 1000,
) -> dict:
    if shard_size <= 0:
        raise ValueError("shard_size must be a positive integer")

    input_path = Path(input_path)
    output_path = Path(output_path)
    input_format = infer_archive_format(input_path)

    if output_path.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output_path}. Set overwrite=True to replace it."
            )
        shutil.rmtree(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    writer = EmbeddingShardWriter(output_path, shard_size=shard_size)
    count = 0

    try:
        for sample in iter_embedding_samples(input_path):
            writer.add(uid=sample["uid"], X=sample["X"], y=sample["y"])
            count += 1

            if progress_every > 0 and count % progress_every == 0:
                print(f"Repacked {count} embeddings from {input_path}...")

            if limit is not None and count >= limit:
                break
    finally:
        writer.close()

    return {
        "input": input_path,
        "format": input_format,
        "output": output_path,
        "shard_size": shard_size,
        "count": count,
    }
