"""URL helpers for UniFS.

Primary supported schemes are ``file`` (local paths) and ``s3``. Other fsspec
schemes may work for open/list when credentials are not required, but path
helpers treat only ``file`` and ``s3`` as first-class.
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse


def as_str(url: str | os.PathLike[str]) -> str:
    """Convert a URL or path-like value to a plain string."""
    return os.fspath(url)


def scheme(url: str | os.PathLike[str]) -> str:
    """Return the storage scheme for a URL (``file`` when unset)."""
    text = as_str(url)
    parsed = urlparse(text)
    if parsed.scheme and parsed.scheme not in {"", "file"}:
        # Windows drive letters look like schemes (C:); treat bare paths as file.
        if len(parsed.scheme) == 1 and text[1:3] in {":\\", ":/"}:
            return "file"
        return parsed.scheme.lower()
    return "file"


def is_local(url: str | os.PathLike[str]) -> bool:
    """Return whether the URL refers to the local filesystem."""
    return scheme(url) == "file"


def is_remote(url: str | os.PathLike[str]) -> bool:
    """Return whether the URL refers to a non-local store."""
    return not is_local(url)


def normalize(url: str | os.PathLike[str]) -> str:
    """Normalize a URL or local path string."""
    text = as_str(url).strip()
    if not text:
        raise ValueError("URL must not be empty.")

    parsed = urlparse(text)
    if scheme(text) == "file":
        if text.startswith("file://"):
            path = Path(parsed.path)
        else:
            path = Path(text).expanduser()
        return str(path)

    # Object-store style: drop trailing slash except bucket root.
    if text.endswith("/") and parsed.path not in {"", "/"}:
        return text.rstrip("/")
    return text


def join(base: str | os.PathLike[str], *parts: object) -> str:
    """Join a base URL with additional path parts."""
    base_text = normalize(base)
    cleaned = [str(part).strip("/") for part in parts if str(part).strip("/")]
    if not cleaned:
        return base_text

    if is_local(base_text):
        return str(Path(base_text).joinpath(*cleaned))

    return f"{base_text.rstrip('/')}/{'/'.join(cleaned)}"


def parent(url: str | os.PathLike[str]) -> str:
    """Return the parent directory or prefix of a URL."""
    text = normalize(url)
    if is_local(text):
        return str(Path(text).parent)

    parsed = urlparse(text)
    path = parsed.path.rstrip("/")
    if not path or path == "/":
        return text
    parent_path = path.rsplit("/", 1)[0]
    if not parent_path:
        parent_path = ""
    netloc = parsed.netloc
    return f"{parsed.scheme}://{netloc}{parent_path}"


def name(url: str | os.PathLike[str]) -> str:
    """Return the final path component of a URL."""
    text = normalize(url)
    if is_local(text):
        return Path(text).name
    return text.rstrip("/").rsplit("/", 1)[-1]


def local_path(url: str | os.PathLike[str]) -> Path:
    """Return a ``Path`` for a local URL. Raises if remote."""
    text = normalize(url)
    if not is_local(text):
        raise ValueError(f"Expected a local path, got remote URL: {text}")
    if text.startswith("file://"):
        return Path(urlparse(text).path)
    return Path(text)


def fs_path(url: str | os.PathLike[str]) -> str:
    """Return the path form expected by fsspec filesystem methods.

    - Local: absolute filesystem path
    - ``s3://``: ``bucket/key`` (s3fs style)
    - Other schemes: path from ``fsspec.core.url_to_fs`` when available
    """
    text = normalize(url)
    if is_local(text):
        return str(local_path(text))

    sch = scheme(text)
    if sch == "s3":
        parsed = urlparse(text)
        key = parsed.path.lstrip("/")
        if not parsed.netloc:
            raise ValueError(f"Invalid remote URL (missing netloc): {text}")
        if not key:
            return parsed.netloc
        return f"{parsed.netloc}/{key}"

    # Generic fsspec protocols (memory://, http://, ...).
    try:
        import fsspec.core

        _, path = fsspec.core.url_to_fs(text)
        return path
    except Exception:
        parsed = urlparse(text)
        if parsed.netloc and parsed.path:
            return f"{parsed.netloc}{parsed.path}"
        return parsed.path or text


def paths_conflict(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> bool:
    """Return True when ``src`` and ``dst`` are equal or one contains the other."""
    src_text = normalize(src)
    dst_text = normalize(dst)
    if src_text == dst_text:
        return True

    if is_local(src_text) and is_local(dst_text):
        src_path = local_path(src_text).resolve()
        dst_path = local_path(dst_text).resolve()
        if src_path == dst_path:
            return True
        try:
            dst_path.relative_to(src_path)
            return True
        except ValueError:
            pass
        try:
            src_path.relative_to(dst_path)
            return True
        except ValueError:
            pass
        return False

    if scheme(src_text) != scheme(dst_text):
        return False

    src_n = src_text.rstrip("/")
    dst_n = dst_text.rstrip("/")
    return src_n == dst_n or dst_n.startswith(src_n + "/") or src_n.startswith(dst_n + "/")
