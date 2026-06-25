import torch
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm
import os
import numpy as np
from pathlib import Path

from .preprocessing import scale_images, scale_volume
from .hiera import Hiera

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

def extract_embeddings_2d(dataset, model_cfg, image_size, device, outpath, HU=False, save_each=False, only_x=False):

    if save_each:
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

    n = len(dataset)
    if not save_each:
        Xs = np.empty((n,768)) #(n, embedding_dim)
        if not only_x:
            ys = np.empty([n, 1])
        idx = 0
    loader = DataLoader(dataset, batch_size=model_cfg["batch_size"], shuffle=False,  num_workers=model_cfg["num_workers"], pin_memory=model_cfg["pin_memory"], collate_fn=collate_samples_factory(only_x))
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
        if save_each:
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
    if not save_each:
        with open(outpath, "wb") as f:
            if only_x:
                np.savez(f, X=Xs)
            else:
                np.savez(f, X=Xs, y=ys)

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
    # build hiera
    Xs = []
    ys = []
    hiera = build_hiera_from_cfg_and_weights(hiera_cfg, hiera_state, device=device)
    if not save_each and not overwrite and os.path.exists(outpath):
        print("Embeddings already generated and overwrite=False")
        return
    for i in tqdm(range(len(dataset)), desc=f"3D Embedding -> {outpath}"):
        
        sample = dataset[i]  # Sample(uid, x=volume, y, meta)
        uid, vol, y = sample.uid, sample.x, sample.y
        if save_each: 
            out_file = os.path.join(outpath, f"{uid}.npz")
            if not overwrite and os.path.exists(out_file):
                continue
        # preprocess volume -> (slice_ids, X_slices_tensor)
        # X_slices: [S,3,image_size,image_size] on device
        X_slices = scale_volume(
            volume=np.asarray(vol),
            axis=axis,
            image_size=image_size,
            method=method,
            device=device,
        )

        # embed in slice mini-batches to control VRAM
        emb_chunks = []
        with torch.no_grad():
            for s0 in range(0, X_slices.shape[0], batch_slices):
                xb = X_slices[s0:s0 + batch_slices]            # [b,3,H,W]
                eb = embed_batch(hiera, xb)                    # [b,D]
                emb_chunks.append(eb.cpu())

        E = torch.cat(emb_chunks, dim=0).numpy().astype(np.float32)  # [S,D]

        # save per-volume file
        if save_each:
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
        ys = np.stack(y)
        with open(outpath, "wb") as f:
            np.savez(
                f,
                X=Xs,
                y = ys
            )