import torch
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm
import os
import numpy as np
from pathlib import Path
from typing import Iterable
import json

from .preprocessing import scale_images, scale_volume
from .hiera import Hiera
from .dinov2 import build_dinov2_from_cfg, embed_dinov2_batch

def build_hiera_from_cfg_and_weights(hiera_cfg, hiera_state, device="cuda"):
    hiera = Hiera(
        embed_dim=hiera_cfg["embed_dim"],
        num_heads=hiera_cfg["num_heads"],
        stages=tuple(hiera_cfg["stages"]),
        global_att_blocks=tuple(hiera_cfg["global_att_blocks"]),
        window_pos_embed_bkg_spatial_size=tuple(hiera_cfg["window_pos_embed_bkg_spatial_size"]),
        return_interm_layers=True,
    )
    hiera.load_state_dict(hiera_state, strict=True)
    hiera.eval().to(device)
    return hiera


def embed_batch(hiera, x):
    """
    x: [B,3,H,W] float in [0,1]
    returns: emb [B, C] where C is last stage channels
    """
    with torch.no_grad():
        feats = hiera(x)                 # list of [B,C,h,w]
    emb = feats[-1].mean(dim=(2, 3))     # global avg pool -> [B,C]
    return emb

def collate_samples_factory(only_x=False):
    def _collate(batch):
        xs = [b.x for b in batch]
        X = torch.stack(xs, dim=0)
        uids = [b.uid for b in batch]

        if only_x:
            return X, None, uids

        ys = np.stack([np.asarray(b.y) for b in batch])
        y = torch.as_tensor(ys)
        return X, y, uids

    return _collate

def extract_embeddings_2d(dataset, model_cfg, image_size, device, outpath, HU=False, save_each=False, only_x=False, overwrite=False):

    save_format = model_cfg.get("save_format", "files" if save_each else "single")
    shard_size = model_cfg.get("shard_size", 1024)
    if save_each or save_format == "sharded":
        Path(outpath).mkdir(parents=True, exist_ok=True)
    checkpoint = model_cfg["checkpoint_path"]
    ckpt = torch.load(checkpoint, map_location="cpu")
    hiera_state = ckpt["hiera"]
    # load config from yaml file (not from medsam2, but from https://huggingface.co/facebook/sam2-hiera-tiny/blob/main/sam2_hiera_t.yaml)
    with open(model_cfg["yaml_path"]) as stream:
        config = yaml.safe_load(stream)
    trunk = config["model"]["image_encoder"]["trunk"]
    hiera_cfg = {
        "embed_dim": trunk["embed_dim"],
        "num_heads": trunk["num_heads"],
        "stages": trunk["stages"],
        "global_att_blocks": trunk["global_att_blocks"],
        "window_pos_embed_bkg_spatial_size": trunk["window_pos_embed_bkg_spatial_size"],
    }
    # build hiera
    hiera = build_hiera_from_cfg_and_weights(hiera_cfg, hiera_state, device=device)

    # generate embeddings
    # medmnist has ready made partitions for train/val/test, so we keep them as is
    # requires a /data folder in the directory

    existing_uids = set()
    dataset_indices = None
    if (save_each or save_format == "sharded") and not overwrite:
        existing_uids = _existing_output_uids(outpath)
        if existing_uids:
            dataset_indices = list(_iter_pending_indices(dataset, existing_uids))
            if not dataset_indices:
                return

    n = len(dataset)
    shard_writer = None
    if save_format == "sharded":
        shard_writer = EmbeddingShardWriter(outpath, shard_size=shard_size)
    elif not save_each:
        Xs = np.empty((n,768)) #(n, embedding_dim)
        if not only_x:
            ys = np.empty([n, 1])
        idx = 0
    loader = DataLoader(
        dataset if dataset_indices is None else torch.utils.data.Subset(dataset, dataset_indices),
        batch_size=model_cfg["batch_size"],
        shuffle=False,
        num_workers=model_cfg["num_workers"],
        pin_memory=model_cfg["pin_memory"],
        collate_fn=collate_samples_factory(only_x),
    )
    for X, y, uids in tqdm(loader, desc=f"Embedding -> {outpath}"):
        batch_size_current = X.shape[0]
        X = X.to(device, non_blocking=True)
        # If X: [B,1,H,W] -> [B,3,H,W]
        if X.shape[1] == 1:
            X = X.repeat(1,3,1,1)
        X = scale_images(X, image_size, HU)
        if not only_x:
            y = y.cpu().numpy()
        emb = embed_batch(hiera, X)
        emb = emb.float().cpu().numpy()
        if shard_writer is not None:
            for ind, emb_i in enumerate(emb):
                y_i = None if only_x else y[ind]
                shard_writer.add(uid=uids[ind], X=emb_i, y=np.asarray(-1 if y_i is None else y_i))
        elif save_each:
            for ind, _ in enumerate(emb):
                sample_path = os.path.join(outpath, str(uids[ind])+".npz")
                with open(sample_path, "wb") as f:
                    if only_x:
                        np.savez(f, x=emb[ind])
                    else:
                        np.savez(f, x=emb[ind], y=y[ind])
        else:
            Xs[idx:idx+batch_size_current] = emb
            if not only_x:
                ys[idx:idx+batch_size_current] = y.astype(np.int64)
            idx+=batch_size_current
    if shard_writer is not None:
        shard_writer.close()
    elif not save_each:
        with open(outpath, "wb") as f:
            if only_x:
                np.savez(f, X=Xs)
            else:
                np.savez(f, X=Xs, y=ys)


def extract_dinov2_embeddings_2d(dataset, model_cfg, image_size, device, outpath, HU=False, save_each=False, only_x=False, overwrite=False):
    save_format = model_cfg.get("save_format", "files" if save_each else "single")
    shard_size = model_cfg.get("shard_size", 1024)
    if save_each or save_format == "sharded":
        Path(outpath).mkdir(parents=True, exist_ok=True)

    dinov2 = build_dinov2_from_cfg(model_cfg, image_size=image_size, device=device)
    pool = model_cfg.get("pool", "cls")
    interpolation = model_cfg.get("interpolation", "bicubic")

    existing_uids = set()
    dataset_indices = None
    if (save_each or save_format == "sharded") and not overwrite:
        existing_uids = _existing_output_uids(outpath)
        if existing_uids:
            dataset_indices = list(_iter_pending_indices(dataset, existing_uids))
            if not dataset_indices:
                return

    n = len(dataset)
    shard_writer = None
    Xs = None
    ys = None
    X_batches = []
    if save_format == "sharded":
        shard_writer = EmbeddingShardWriter(outpath, shard_size=shard_size)
    elif not save_each:
        emb_dim = model_cfg.get("embedding_dim", getattr(dinov2, "num_features", None))
        if emb_dim is not None:
            Xs = np.empty((n, int(emb_dim)), dtype=np.float32)
        if not only_x:
            ys = np.empty([n, 1])
        idx = 0

    loader = DataLoader(
        dataset if dataset_indices is None else torch.utils.data.Subset(dataset, dataset_indices),
        batch_size=model_cfg["batch_size"],
        shuffle=False,
        num_workers=model_cfg["num_workers"],
        pin_memory=model_cfg["pin_memory"],
        collate_fn=collate_samples_factory(only_x),
    )
    for X, y, uids in tqdm(loader, desc=f"DINOv2 Embedding -> {outpath}"):
        batch_size_current = X.shape[0]
        X = X.to(device, non_blocking=True)
        if X.shape[1] == 1:
            X = X.repeat(1, 3, 1, 1)
        X = scale_images(X, image_size, HU, interpolation=interpolation)
        if not only_x:
            y = y.cpu().numpy()
        emb = embed_dinov2_batch(dinov2, X, pool=pool)
        emb = emb.float().cpu().numpy()

        if shard_writer is not None:
            for ind, emb_i in enumerate(emb):
                y_i = None if only_x else y[ind]
                shard_writer.add(uid=uids[ind], X=emb_i, y=np.asarray(-1 if y_i is None else y_i))
        elif save_each:
            for ind, _ in enumerate(emb):
                sample_path = os.path.join(outpath, str(uids[ind]) + ".npz")
                with open(sample_path, "wb") as f:
                    if only_x:
                        np.savez(f, x=emb[ind])
                    else:
                        np.savez(f, x=emb[ind], y=y[ind])
        else:
            if Xs is None:
                X_batches.append(emb)
            else:
                Xs[idx:idx + batch_size_current] = emb
            if not only_x:
                ys[idx:idx + batch_size_current] = y.astype(np.int64)
            idx += batch_size_current

    if shard_writer is not None:
        shard_writer.close()
    elif not save_each:
        if Xs is None:
            Xs = np.concatenate(X_batches, axis=0)
        with open(outpath, "wb") as f:
            if only_x:
                np.savez(f, X=Xs)
            else:
                np.savez(f, X=Xs, y=ys)

def sample_collate(batch):
    # batch is a list of Sample objects: [Sample, Sample, ...]
    uids = [item.uid for item in batch]
    volumes = [item.x for item in batch]
    labels = [item.y for item in batch]
    metas = [item.meta for item in batch]
    
    return uids, volumes, labels, metas


def sample_collate_factory(
    preprocess_volume=False,
    *,
    axis=0,
    image_size=None,
    method="percentile",
    interpolation="bilinear",
):
    def _collate(batch):
        uids = [item.uid for item in batch]
        labels = [item.y for item in batch]
        metas = [item.meta for item in batch]

        if preprocess_volume:
            volumes = [
                scale_volume(
                    volume=item.x,
                    axis=axis,
                    image_size=image_size,
                    method=method,
                    device="cpu",
                    interpolation=interpolation,
                )
                for item in batch
            ]
        else:
            volumes = [item.x for item in batch]

        return uids, volumes, labels, metas

    return _collate


def _existing_output_uids(outpath: str) -> set[str]:
    outdir = Path(outpath)
    if not outdir.exists():
        return set()
    manifest_path = outdir / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        return {sample["uid"] for sample in manifest.get("samples", [])}
    return {path.stem for path in outdir.glob("*.npz")}


def _iter_pending_indices(dataset, existing_uids: set[str]) -> Iterable[int]:
    if not existing_uids:
        return range(len(dataset))

    pending = []
    uid_for_index = getattr(dataset, "uid_for_index", None)
    for index in range(len(dataset)):
        uid = None
        if callable(uid_for_index):
            uid = uid_for_index(index)
        else:
            dataset_name = getattr(dataset, "dataset_name", None)
            split = getattr(dataset, "split", None)
            if dataset_name is not None and split is not None:
                uid = f"{dataset_name}:{split}:{index:06d}"

        if uid is None:
            sample = dataset[index]
            uid = sample.uid

        if uid not in existing_uids:
            pending.append(index)
    return pending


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
        self._buffer_uid.append(uid)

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

def extract_embeddings_3d(dataset, model_cfg, image_size, device, outpath, axis=0, batch_slices=16, method="percentile", save_each=True, overwrite=False):
    if save_each:
        Path(outpath).mkdir(parents=True, exist_ok=True)
    
    ckpt = torch.load(model_cfg["checkpoint_path"], map_location="cpu")
    hiera_state = ckpt["hiera"]
    with open(model_cfg["yaml_path"]) as stream:
        config = yaml.safe_load(stream)
    trunk = config["model"]["image_encoder"]["trunk"]
    hiera_cfg = {
        "embed_dim": trunk["embed_dim"],
        "num_heads": trunk["num_heads"],
        "stages": trunk["stages"],
        "global_att_blocks": trunk["global_att_blocks"],
        "window_pos_embed_bkg_spatial_size": trunk["window_pos_embed_bkg_spatial_size"],
    }

    existing_uids = set()
    dataset_indices = None
    if save_each and not overwrite:
        existing_uids = _existing_output_uids(outpath)
        if existing_uids:
            dataset_indices = list(_iter_pending_indices(dataset, existing_uids))
            if not dataset_indices:
                return

    num_workers = model_cfg["num_workers"]
    pin_memory = model_cfg.get("pin_memory", False)
    persistent_workers = model_cfg.get("persistent_workers", num_workers > 0)
    prefetch_factor = model_cfg.get("prefetch_factor", 2)

    loader = DataLoader(
        dataset if dataset_indices is None else torch.utils.data.Subset(dataset, dataset_indices),
        batch_size=1,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers if num_workers > 0 else False,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        collate_fn=sample_collate_factory(
            preprocess_volume=True,
            axis=axis,
            image_size=image_size,
            method=method,
        ),
        shuffle=False,
    )

    # Initialize lists here to avoid UnboundLocalError
    Xs = []
    ys = []
    save_format = model_cfg.get("save_format", "files")
    shard_size = model_cfg.get("shard_size", 256)
    shard_writer = None
    if save_each and save_format == "sharded":
        shard_writer = EmbeddingShardWriter(outpath, shard_size=shard_size)

    hiera = build_hiera_from_cfg_and_weights(hiera_cfg, hiera_state, device=device)

    # The loader now returns lists due to the collate_fn
    for uids, volumes, labels, metas in tqdm(loader, desc=f"3D Embedding -> {outpath}"):
        uid = uids[0]
        X_slices = volumes[0]
        y = labels[0]
        if save_each and shard_writer is None:
            out_file = os.path.join(outpath, f"{uid}.npz")

        # GPU workload occurs here (maintaining chunked loops for VRAM management)
        emb_chunks = []
        with torch.no_grad():
            for s0 in range(0, X_slices.shape[0], batch_slices):
                xb = X_slices[s0:s0 + batch_slices].to(device, non_blocking=pin_memory)
                eb = embed_batch(hiera, xb)
                emb_chunks.append(eb.cpu())

        E = torch.cat(emb_chunks, dim=0).numpy().astype(np.float32)  # [S,D]

        # Save per-volume file
        if save_each:
            if shard_writer is not None:
                shard_writer.add(uid=uid, X=E, y=np.asarray(y))
            else:
                with open(out_file, "wb") as f:
                    np.savez(
                        f,
                        X=E,
                        y=np.asarray(y),
                        uid=np.array(uid),
                    )
        else:
            Xs.append(E)
            ys.append(np.asarray(y))
            
    if not save_each:
        Xs = np.stack(Xs)
        ys = np.stack(ys)
        with open(outpath, "wb") as f:
            np.savez(
                f,
                X=Xs,
                y=ys
            )
    elif shard_writer is not None:
        shard_writer.close()


def extract_dinov2_embeddings_3d(
    dataset,
    model_cfg,
    image_size,
    device,
    outpath,
    axis=0,
    batch_slices=16,
    method="percentile",
    save_each=True,
    overwrite=False,
):
    if save_each:
        Path(outpath).mkdir(parents=True, exist_ok=True)

    existing_uids = set()
    dataset_indices = None
    if save_each and not overwrite:
        existing_uids = _existing_output_uids(outpath)
        if existing_uids:
            dataset_indices = list(_iter_pending_indices(dataset, existing_uids))
            if not dataset_indices:
                return

    num_workers = model_cfg["num_workers"]
    pin_memory = model_cfg.get("pin_memory", False)
    persistent_workers = model_cfg.get("persistent_workers", num_workers > 0)
    prefetch_factor = model_cfg.get("prefetch_factor", 2)
    interpolation = model_cfg.get("interpolation", "bicubic")
    batch_slices = model_cfg.get("batch_slices", batch_slices)

    loader = DataLoader(
        dataset if dataset_indices is None else torch.utils.data.Subset(dataset, dataset_indices),
        batch_size=1,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers if num_workers > 0 else False,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        collate_fn=sample_collate_factory(
            preprocess_volume=True,
            axis=axis,
            image_size=image_size,
            method=method,
            interpolation=interpolation,
        ),
        shuffle=False,
    )

    Xs = []
    ys = []
    save_format = model_cfg.get("save_format", "files")
    shard_size = model_cfg.get("shard_size", 256)
    shard_writer = None
    if save_each and save_format == "sharded":
        shard_writer = EmbeddingShardWriter(outpath, shard_size=shard_size)

    dinov2 = build_dinov2_from_cfg(model_cfg, image_size=image_size, device=device)
    pool = model_cfg.get("pool", "cls")

    for uids, volumes, labels, metas in tqdm(loader, desc=f"DINOv2 3D Embedding -> {outpath}"):
        uid = uids[0]
        X_slices = volumes[0]
        y = labels[0]
        if save_each and shard_writer is None:
            out_file = os.path.join(outpath, f"{uid}.npz")

        emb_chunks = []
        with torch.no_grad():
            for s0 in range(0, X_slices.shape[0], batch_slices):
                xb = X_slices[s0:s0 + batch_slices].to(device, non_blocking=pin_memory)
                eb = embed_dinov2_batch(dinov2, xb, pool=pool)
                emb_chunks.append(eb.cpu())

        E = torch.cat(emb_chunks, dim=0).numpy().astype(np.float32)

        if save_each:
            if shard_writer is not None:
                shard_writer.add(uid=uid, X=E, y=np.asarray(y))
            else:
                with open(out_file, "wb") as f:
                    np.savez(
                        f,
                        X=E,
                        y=np.asarray(y),
                        uid=np.array(uid),
                    )
        else:
            Xs.append(E)
            ys.append(np.asarray(y))

    if not save_each:
        Xs = np.stack(Xs)
        ys = np.stack(ys)
        with open(outpath, "wb") as f:
            np.savez(
                f,
                X=Xs,
                y=ys,
            )
    elif shard_writer is not None:
        shard_writer.close()
