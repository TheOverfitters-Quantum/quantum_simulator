"""Object store for large artifacts: distributions, and later model bundles (SS-11).

Rows in PostgreSQL keep only a reference (``uri``) and a hash; the bytes live here.
Two backends with the same interface:

* ``S3ObjectStore``: MinIO in development, any S3-compatible store elsewhere;
* ``LocalObjectStore``: a directory, for tests and single-machine runs.

``open_store()`` picks one from the environment: ``OBJECT_STORE_ENDPOINT`` set means
S3, otherwise ``OBJECT_STORE_DIR`` (default ``./data/objects``).

This module does not import Qiskit; it lives in quant_core because both the API and
the worker need it.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Mapping, Optional, Protocol


class ObjectNotFound(KeyError):
    pass


class IntegrityError(ValueError):
    """Stored bytes do not match the recorded sha256."""


@dataclass(frozen=True)
class StoredObject:
    uri: str
    key: str
    sha256: str
    size: int


def _check_key(key: str) -> str:
    path = PurePosixPath(key)
    if not key or path.is_absolute() or ".." in path.parts or key.endswith("/"):
        raise ValueError(f"Invalid object key: {key!r}")
    return str(path)


class ObjectStore(Protocol):
    def put_bytes(self, key: str, data: bytes, content_type: str = ...) -> StoredObject: ...
    def get_bytes(self, key: str) -> bytes: ...
    def exists(self, key: str) -> bool: ...
    def delete(self, key: str) -> None: ...


class LocalObjectStore:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root).resolve()

    def _path(self, key: str) -> Path:
        return self.root / _check_key(key)

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> StoredObject:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)  # atomic: readers never see half a file
        return StoredObject(path.as_uri(), key, hashlib.sha256(data).hexdigest(), len(data))

    def get_bytes(self, key: str) -> bytes:
        try:
            return self._path(key).read_bytes()
        except FileNotFoundError as exc:
            raise ObjectNotFound(key) from exc

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)


class S3ObjectStore:
    def __init__(self, bucket: str, endpoint_url: Optional[str] = None, access_key: Optional[str] = None,
                 secret_key: Optional[str] = None, region: str = "us-east-1", create_bucket: bool = True):
        import boto3  # optional dependency: only S3 users need it

        self.bucket = bucket
        self.client = boto3.client(
            "s3", endpoint_url=endpoint_url, aws_access_key_id=access_key,
            aws_secret_access_key=secret_key, region_name=region,
        )
        if create_bucket:
            self._ensure_bucket()

    def _ensure_bucket(self) -> None:
        from botocore.exceptions import ClientError

        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError:
            self.client.create_bucket(Bucket=self.bucket)

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> StoredObject:
        key = _check_key(key)
        sha = hashlib.sha256(data).hexdigest()
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type,
                               Metadata={"sha256": sha})
        return StoredObject(f"s3://{self.bucket}/{key}", key, sha, len(data))

    def get_bytes(self, key: str) -> bytes:
        try:
            return self.client.get_object(Bucket=self.bucket, Key=_check_key(key))["Body"].read()
        except self.client.exceptions.NoSuchKey as exc:
            raise ObjectNotFound(key) from exc

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.client.head_object(Bucket=self.bucket, Key=_check_key(key))
            return True
        except ClientError:
            return False

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=_check_key(key))


def open_store(env: Optional[Mapping[str, str]] = None) -> ObjectStore:
    env = os.environ if env is None else env
    endpoint = env.get("OBJECT_STORE_ENDPOINT")
    if endpoint:
        return S3ObjectStore(
            bucket=env.get("OBJECT_STORE_BUCKET", "artifacts"), endpoint_url=endpoint,
            access_key=env.get("OBJECT_STORE_ACCESS_KEY"), secret_key=env.get("OBJECT_STORE_SECRET_KEY"),
        )
    return LocalObjectStore(env.get("OBJECT_STORE_DIR", "data/objects"))


# --- JSON helpers -----------------------------------------------------------


def put_json(store: ObjectStore, key: str, obj) -> StoredObject:
    """Gzipped, canonical JSON (sorted keys, mtime 0): same object → same bytes → same hash."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return store.put_bytes(key, gzip.compress(raw, mtime=0), content_type="application/gzip")


def get_json(store: ObjectStore, key: str, expected_sha256: Optional[str] = None):
    data = store.get_bytes(key)
    if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise IntegrityError(f"sha256 mismatch for {key}")
    return json.loads(gzip.decompress(data))
