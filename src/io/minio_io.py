import io
import mimetypes
import os
from pathlib import Path
from typing import List, Optional

from minio import Minio
from minio.error import S3Error


DEFAULT_LARGE_FILE_THRESHOLD = 50_000


def env_flag(name: str, default: bool = True) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def get_minio_client(
    endpoint: Optional[str] = None,
    access_key: Optional[str] = None,
    secret_key: Optional[str] = None,
    secure: Optional[bool] = None,
) -> Minio:
    endpoint = endpoint or os.environ.get("MINIO_ENDPOINT")
    access_key = access_key or os.environ.get("MINIO_ACCESS_KEY")
    secret_key = secret_key or os.environ.get("MINIO_SECRET_KEY")
    secure = env_flag("MINIO_SECURE", True) if secure is None else secure

    missing = [
        name
        for name, value in {
            "MINIO_ENDPOINT": endpoint,
            "MINIO_ACCESS_KEY": access_key,
            "MINIO_SECRET_KEY": secret_key,
        }.items()
        if not value
    ]
    if missing:
        raise ValueError(f"Missing MinIO configuration: {', '.join(missing)}")

    return Minio(
        endpoint=endpoint,
        access_key=access_key,
        secret_key=secret_key,
        secure=secure,
    )


def object_exists(client: Minio, bucket: str, object_name: str) -> bool:
    try:
        client.stat_object(bucket, object_name)
        return True
    except S3Error as exc:
        if exc.code in {"NoSuchKey", "NoSuchObject", "NoSuchBucket"}:
            return False
        raise


def upload_object(
    client: Minio,
    bucket: str,
    object_name: str,
    file_stream,
    content_type: Optional[str] = None,
    metadata: Optional[dict] = None,
    large_file_threshold: int = DEFAULT_LARGE_FILE_THRESHOLD,
):
    if not content_type:
        content_type, _ = mimetypes.guess_type(object_name)
    content_type = content_type or "application/octet-stream"

    try:
        file_stream.seek(0, 2)
        size = file_stream.tell()
        file_stream.seek(0)
    except Exception:
        size = -1

    if size < 0 or size > large_file_threshold:
        client.put_object(
            bucket_name=bucket,
            object_name=object_name,
            data=file_stream,
            length=-1,
            part_size=10 * 1024 * 1024,
            content_type=content_type,
            metadata=metadata or {},
        )
    else:
        client.put_object(
            bucket_name=bucket,
            object_name=object_name,
            data=file_stream,
            length=size,
            content_type=content_type,
            metadata=metadata or {},
        )


def upload_bytes(
    client: Minio,
    bucket: str,
    object_name: str,
    data: bytes,
    content_type: Optional[str] = None,
    metadata: Optional[dict] = None,
):
    upload_object(
        client=client,
        bucket=bucket,
        object_name=object_name,
        file_stream=io.BytesIO(data),
        content_type=content_type,
        metadata=metadata,
    )


def download_bytes(client: Minio, bucket: str, object_name: str) -> bytes:
    response = client.get_object(bucket, object_name)
    try:
        return response.read()
    finally:
        response.close()
        response.release_conn()


def list_objects(client: Minio, bucket: str, prefix: str = "", recursive: bool = True) -> List[str]:
    prefix = prefix.lstrip("/")
    return [
        obj.object_name
        for obj in client.list_objects(bucket, prefix=prefix, recursive=recursive)
        if not obj.is_dir
    ]


def upload_file(
    client: Minio,
    bucket: str,
    local_path: Path,
    object_name: str,
    content_type: Optional[str] = None,
    metadata: Optional[dict] = None,
):
    with open(local_path, "rb") as file_stream:
        upload_object(
            client=client,
            bucket=bucket,
            object_name=object_name,
            file_stream=file_stream,
            content_type=content_type,
            metadata=metadata,
        )
