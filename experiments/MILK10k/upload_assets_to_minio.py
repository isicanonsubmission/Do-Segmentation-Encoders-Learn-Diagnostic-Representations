import argparse
from pathlib import Path

from src.io.minio_io import get_minio_client, object_exists, upload_file


def parse_args():
    parser = argparse.ArgumentParser(description="Upload MILK10k assets to MinIO.")
    parser.add_argument("--bucket", default=None, help="Defaults to MINIO_BUCKET.")
    parser.add_argument("--data-root", type=Path, default=Path("resources/data/milk10k"))
    parser.add_argument("--checkpoint-path", type=Path, default=Path("resources/hiera_only.pth"))
    parser.add_argument("--yaml-path", type=Path, default=Path("resources/sam2_hiera_t.yaml"))
    parser.add_argument("--data-prefix", default="data/milk10k")
    parser.add_argument("--model-prefix", default="models")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Optional file limit for smoke uploads.")
    return parser.parse_args()


def upload_path(client, bucket: str, local_path: Path, object_name: str, overwrite: bool):
    if not overwrite and object_exists(client, bucket, object_name):
        return "skipped"
    upload_file(client, bucket, local_path, object_name)
    return "uploaded"


def main():
    args = parse_args()
    client = get_minio_client()
    bucket = args.bucket
    if not bucket:
        import os

        bucket = os.environ.get("MINIO_BUCKET")
    if not bucket:
        raise ValueError("--bucket or MINIO_BUCKET is required")

    files = []
    files.append((args.checkpoint_path, f"{args.model_prefix.strip('/')}/{args.checkpoint_path.name}"))
    files.append((args.yaml_path, f"{args.model_prefix.strip('/')}/{args.yaml_path.name}"))

    data_prefix = args.data_prefix.strip("/")
    for path in sorted(args.data_root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(args.data_root)
            files.append((path, f"{data_prefix}/{rel.as_posix()}"))

    if args.limit is not None:
        files = files[: args.limit]

    uploaded = 0
    skipped = 0
    for idx, (local_path, object_name) in enumerate(files, start=1):
        result = upload_path(client, bucket, local_path, object_name, args.overwrite)
        if result == "uploaded":
            uploaded += 1
        else:
            skipped += 1
        if idx == 1 or idx % 250 == 0 or idx == len(files):
            print(f"{idx}/{len(files)} processed | uploaded={uploaded} skipped={skipped}")

    print(f"Done: uploaded={uploaded}, skipped={skipped}, total={len(files)}")


if __name__ == "__main__":
    main()
