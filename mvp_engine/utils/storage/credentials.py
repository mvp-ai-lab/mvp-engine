"""Credential loading for S3-compatible object stores."""

from __future__ import annotations

import configparser
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


@dataclass(frozen=True, slots=True)
class S3Credentials:
    """Credentials and client settings for an S3-compatible endpoint."""

    bucket: str
    access_key: str
    secret_key: str
    session_token: str | None = None
    endpoint_url: str | None = None
    region: str | None = None
    addressing_style: str = "virtual"
    verify: bool = True
    signature_version: str | None = None


def default_credentials_dir() -> Path:
    """Resolve the default credentials directory.

    Order:
    1. ``MVP_CREDENTIALS_DIR``
    2. ``./credentials`` under the current working directory
    """
    env_dir = os.environ.get("MVP_CREDENTIALS_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.cwd() / "credentials"


def split_s3_uri(uri: str | os.PathLike[str]) -> tuple[str, str]:
    """Split ``s3://bucket/key`` into ``(bucket, key)``."""
    parsed = urlparse(os.fspath(uri))
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def load_s3_credentials(
    uri: str | os.PathLike[str],
    credentials_dir: str | os.PathLike[str] | None = None,
) -> S3Credentials:
    """Load S3 credentials for the bucket in ``uri``.

    Looks under ``credentials_dir`` for ``{bucket}.json``, ``{bucket}``,
    ``{bucket}.ini``, or a shared ``credentials`` ini file.
    """
    bucket, _ = split_s3_uri(uri)
    root = Path(credentials_dir) if credentials_dir is not None else default_credentials_dir()

    data: dict[str, Any] | None = None
    credential_path: Path | None = None
    for candidate in (root / f"{bucket}.json", root / bucket):
        if candidate.is_file():
            loaded = json.loads(candidate.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError(f"S3 credentials in {candidate} must be a JSON object.")
            data = loaded
            credential_path = candidate
            break

    if data is None:
        for candidate in (root / f"{bucket}.ini", root / "credentials"):
            if candidate.is_file():
                data = _read_ini_credentials(candidate, bucket)
                if data is not None:
                    break

    if data is None:
        raise FileNotFoundError(f"S3 credentials for bucket {bucket!r} were not found under {root}.")

    if credential_path is not None:
        data = _maybe_refresh_credentials(credential_path, data)

    access_key = _first_non_empty(data, "aws_access_key_id", "access_key", "ak")
    secret_key = _first_non_empty(data, "aws_secret_access_key", "secret_key", "sk")
    if not access_key or not secret_key:
        raise ValueError(f"S3 credentials for bucket {bucket!r} under {root} are missing access or secret key.")

    return S3Credentials(
        bucket=bucket,
        access_key=str(access_key),
        secret_key=str(secret_key),
        session_token=_optional_str(_first_non_empty(data, "aws_session_token", "session_token", "token")),
        endpoint_url=_optional_str(_first_non_empty(data, "endpoint_url", "aws_endpoint_url", "aws_endpoint")),
        region=_optional_str(_first_non_empty(data, "region", "aws_region")),
        addressing_style=str(_first_non_empty(data, "addressing_style", "aws_addressing_style") or "virtual"),
        verify=_as_bool(_first_non_empty(data, "verify", "aws_verify_ssl"), default=True),
        signature_version=_optional_str(
            _first_non_empty(data, "signature_version", "aws_signature_version", "signature")
        ),
    )


def credentials_fingerprint(credentials: S3Credentials) -> str:
    """Return a stable hash fingerprint used to invalidate cached S3 clients.

    Sensitive fields are hashed with SHA-256 so the plaintext access/secret
    keys never appear in the fingerprint or anything derived from it.
    """
    raw = "|".join(
        [
            credentials.bucket,
            credentials.access_key,
            credentials.secret_key,
            credentials.session_token or "",
            credentials.endpoint_url or "",
            credentials.region or "",
            credentials.addressing_style,
            str(credentials.verify),
            credentials.signature_version or "",
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def s3_fsspec_kwargs(
    uri: str | os.PathLike[str],
    credentials_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Build fsspec/s3fs kwargs for an S3 URI."""
    credentials = load_s3_credentials(uri, credentials_dir=credentials_dir)
    return s3_fsspec_kwargs_from_credentials(credentials)


def s3_fsspec_kwargs_from_credentials(credentials: S3Credentials) -> dict[str, Any]:
    """Build fsspec/s3fs kwargs from loaded credentials."""
    client_kwargs: dict[str, Any] = {"verify": credentials.verify}
    if credentials.endpoint_url:
        client_kwargs["endpoint_url"] = credentials.endpoint_url
    if credentials.region:
        client_kwargs["region_name"] = credentials.region

    config_kwargs: dict[str, Any] = {
        "s3": {"addressing_style": credentials.addressing_style},
    }
    # Only force signature version when explicitly configured; otherwise use botocore defaults (SigV4).
    if credentials.signature_version:
        config_kwargs["signature_version"] = credentials.signature_version

    return {
        "anon": False,
        "key": credentials.access_key,
        "secret": credentials.secret_key,
        "token": credentials.session_token,
        "use_ssl": True,
        "client_kwargs": client_kwargs,
        "config_kwargs": config_kwargs,
        # Internal marker used by UniFS client cache invalidation.
        "_unifs_fingerprint": credentials_fingerprint(credentials),
    }


def _maybe_refresh_credentials(path: Path, data: dict[str, Any]) -> dict[str, Any]:
    refresh = data.get("refresh")
    if refresh is None:
        return data
    if not isinstance(refresh, dict):
        raise ValueError(f"S3 credential refresh configuration in {path} must be an object.")
    callable_value = refresh.get("callable")
    if not isinstance(callable_value, str) or not callable_value:
        raise ValueError(f"S3 credential refresh configuration in {path} has an invalid callable.")

    timeout_seconds = float(refresh.get("timeout_seconds", 360))
    module_name, _, attr_name = callable_value.partition(":")
    if not module_name or not attr_name:
        if ":" not in callable_value and "." in callable_value:
            module_name, attr_name = callable_value.rsplit(".", 1)
        else:
            raise ValueError(
                f"S3 credential refresh callable must be 'module:attr' or 'module.attr', got {callable_value!r}."
            )

    import importlib

    module = importlib.import_module(module_name)
    refresh_fn = getattr(module, attr_name)
    refresh_fn(path, timeout=timeout_seconds)
    refreshed = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(refreshed, dict):
        raise ValueError(f"S3 credential refresh produced invalid JSON in {path}.")
    return refreshed


def _read_ini_credentials(path: Path, bucket: str) -> dict[str, Any] | None:
    parser = configparser.ConfigParser()
    parser.read(path)
    section = bucket if parser.has_section(bucket) else "default" if parser.has_section("default") else None
    if section is None:
        return None
    return dict(parser.items(section))


def _first_non_empty(data: dict[str, Any], *keys: str) -> Any | None:
    for key in keys:
        value = data.get(key)
        if value not in (None, ""):
            return value
    return None


def _optional_str(value: Any | None) -> str | None:
    if value is None or value == "":
        return None
    return str(value)


def _as_bool(value: Any | None, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default
