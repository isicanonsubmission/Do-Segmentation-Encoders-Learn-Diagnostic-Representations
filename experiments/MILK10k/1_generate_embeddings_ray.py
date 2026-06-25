import argparse
import io
import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import ray
import torch
import yaml
from PIL import Image
from torchvision import transforms

from experiments.MILK10k.config import IMAGE_SIZE, MODEL_CFG, SEED
from src.embedding.embedding import build_hiera_from_cfg_and_weights, embed_batch
from src.embedding.preprocessing import scale_images
from src.io.minio_io import get_minio_client, object_exists, upload_bytes
from src.utils.utils import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Generate MILK10k embeddings with Ray.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("resources/data/milk10k/MILK10k_Training_Input"),
        help="Directory with MILK10k input images arranged as class/image files.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("outputs/embeddings/milk10k"),
        help="Directory where one <uid>.npz file per image will be written.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=Path(MODEL_CFG["checkpoint_path"]),
        help="Path to the Hiera checkpoint.",
    )
    parser.add_argument(
        "--yaml-path",
        type=Path,
        default=Path(MODEL_CFG["yaml_path"]),
        help="Path to the SAM2/Hiera YAML config.",
    )
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=MODEL_CFG["batch_size"])
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="Optional image limit for smoke tests.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate embeddings that already exist.")
    parser.add_argument(
        "--storage-backend",
        choices=["local", "minio"],
        default="local",
        help="Where generated .npz embeddings should be written.",
    )
    parser.add_argument("--minio-bucket", type=str, default=os.environ.get("MINIO_BUCKET"))
    parser.add_argument("--minio-prefix", type=str, default="embeddings/milk10k")
    return parser.parse_args()


def discover_images(input_dir: Path) -> List[str]:
    paths = sorted(str(path) for path in input_dir.glob("*/*") if path.is_file())
    if not paths:
        raise FileNotFoundError(f"No image files found under {input_dir}")
    return paths


def split_shards(items: List[str], n_shards: int) -> List[List[str]]:
    n_shards = max(1, min(n_shards, len(items)))
    return [items[i::n_shards] for i in range(n_shards)]


@ray.remote(num_gpus=1)
class EmbeddingWorker:
    def __init__(
        self,
        checkpoint_path,
        yaml_path,
        image_size,
        batch_size,
        outdir,
        overwrite,
        storage_backend,
        minio_bucket: Optional[str],
        minio_prefix: str,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.image_size = image_size
        self.batch_size = batch_size
        self.outdir = Path(outdir)
        self.overwrite = overwrite
        self.to_tensor = transforms.ToTensor()
        self.storage_backend = storage_backend
        self.minio_bucket = minio_bucket
        self.minio_prefix = minio_prefix.strip("/")
        self.minio = None

        if self.storage_backend == "minio":
            if not self.minio_bucket:
                raise ValueError("--minio-bucket or MINIO_BUCKET is required for MinIO output")
            self.minio = get_minio_client()

        ckpt = torch.load(checkpoint_path, map_location="cpu")
        with open(yaml_path) as stream:
            config = yaml.safe_load(stream)

        trunk = config["model"]["image_encoder"]["trunk"]
        hiera_cfg = {
            "embed_dim": trunk["embed_dim"],
            "num_heads": trunk["num_heads"],
            "stages": trunk["stages"],
            "global_att_blocks": trunk["global_att_blocks"],
            "window_pos_embed_bkg_spatial_size": trunk["window_pos_embed_bkg_spatial_size"],
        }
        self.hiera = build_hiera_from_cfg_and_weights(hiera_cfg, ckpt["hiera"], device=self.device)
        if self.storage_backend == "local":
            self.outdir.mkdir(parents=True, exist_ok=True)

    def _load_image(self, image_path: str):
        path = Path(image_path)
        uid = path.stem
        img = Image.open(path).convert("RGB")
        return uid, self.to_tensor(img)

    def _save_embedding(self, uid: str, emb: np.ndarray):
        if self.storage_backend == "minio":
            return self._save_embedding_minio(uid, emb)

        out_path = self.outdir / f"{uid}.npz"
        if out_path.exists() and not self.overwrite:
            return "skipped"

        tmp_path = self.outdir / f".{uid}.{os.getpid()}.tmp.npz"
        with open(tmp_path, "wb") as f:
            np.savez(f, X=emb)
        os.replace(tmp_path, out_path)
        return "written"

    def _save_embedding_minio(self, uid: str, emb: np.ndarray):
        object_name = f"{self.minio_prefix}/{uid}.npz" if self.minio_prefix else f"{uid}.npz"
        if not self.overwrite and object_exists(self.minio, self.minio_bucket, object_name):
            return "skipped"

        buffer = io.BytesIO()
        np.savez(buffer, X=emb)
        upload_bytes(
            client=self.minio,
            bucket=self.minio_bucket,
            object_name=object_name,
            data=buffer.getvalue(),
            content_type="application/octet-stream",
            metadata={"uid": uid},
        )
        return "written"

    def embed_paths(self, worker_id: int, image_paths: List[str]):
        written = 0
        skipped = 0
        failed = []
        total = len(image_paths)

        for start in range(0, len(image_paths), self.batch_size):
            batch_paths = image_paths[start : start + self.batch_size]
            try:
                loaded = [self._load_image(path) for path in batch_paths]
                uids = [uid for uid, _ in loaded]
                X = torch.stack([x for _, x in loaded], dim=0).to(self.device, non_blocking=True)
                X = scale_images(X, self.image_size)
                emb = embed_batch(self.hiera, X).float().cpu().numpy()

                for uid, row in zip(uids, emb):
                    result = self._save_embedding(uid, row)
                    if result == "written":
                        written += 1
                    else:
                        skipped += 1
            except Exception as exc:
                failed.append({"paths": batch_paths, "error": repr(exc)})

            processed = min(start + self.batch_size, total)
            if processed == total or processed % (self.batch_size * 10) == 0:
                print(
                    f"worker={worker_id} processed={processed}/{total} "
                    f"written={written} skipped={skipped} failed_batches={len(failed)}",
                    flush=True,
                )

        return {"written": written, "skipped": skipped, "failed": failed}


def main():
    args = parse_args()
    set_seed(SEED)

    ray.init(address="auto")

    if args.storage_backend == "minio" and not args.minio_bucket:
        raise ValueError("--minio-bucket or MINIO_BUCKET is required for MinIO output")

    image_paths = discover_images(args.input_dir)
    if args.limit is not None:
        image_paths = image_paths[: args.limit]

    shards = split_shards(image_paths, args.num_workers)
    print(f"Discovered {len(image_paths)} images; launching {len(shards)} Ray GPU workers.")

    workers = [
        EmbeddingWorker.remote(
            str(args.checkpoint_path),
            str(args.yaml_path),
            args.image_size,
            args.batch_size,
            str(args.outdir),
            args.overwrite,
            args.storage_backend,
            args.minio_bucket,
            args.minio_prefix,
        )
        for _ in shards
    ]
    refs = [
        worker.embed_paths.remote(worker_id, shard)
        for worker_id, (worker, shard) in enumerate(zip(workers, shards), start=1)
    ]
    results = ray.get(refs)

    written = sum(result["written"] for result in results)
    skipped = sum(result["skipped"] for result in results)
    failed = [failure for result in results for failure in result["failed"]]

    print(f"Embedding complete: written={written}, skipped={skipped}, failed_batches={len(failed)}")
    if failed:
        for failure in failed[:10]:
            print(f"FAILED: {failure}")
        raise RuntimeError(f"{len(failed)} embedding batches failed")


if __name__ == "__main__":
    main()
