"""Download a known dataset before handing it to a file reader."""

import hashlib
from collections.abc import Generator
from contextlib import contextmanager
from io import BytesIO
from tempfile import TemporaryFile
from typing import BinaryIO

import httpx
import numpy as np

from drnb import __version__

_USER_AGENT = f"drnb/{__version__} (+https://github.com/jlmelville/drnb)"


def _require_https(request: httpx.Request) -> None:
    if request.url.scheme != "https":
        raise ValueError("Dataset downloads and redirects must use HTTPS")


@contextmanager
def _https_stream(url: str) -> Generator[httpx.Response]:
    with (
        httpx.Client(
            headers={"User-Agent": _USER_AGENT},
            follow_redirects=True,
            event_hooks={"request": [_require_https]},
            timeout=60,
        ) as client,
        client.stream("GET", url) as response,
    ):
        response.raise_for_status()
        yield response


def download_bytes(url: str) -> bytes:
    """Fetch a file over HTTPS, checking redirects and status before reading."""
    with _https_stream(url) as response:
        return response.read()


def download_npy(url: str) -> np.ndarray:
    """Read a single array without deserializing Python objects."""
    with BytesIO(download_bytes(url)) as file:
        array = np.load(file, allow_pickle=False)
        if not isinstance(array, np.ndarray):
            raise ValueError("Expected a single .npy array")
        return array


@contextmanager
def verified_download(url: str, *, sha256: str) -> Generator[BinaryIO]:
    """Yield a seekable temporary file only if it matches the expected SHA-256."""
    digest = hashlib.sha256()
    with TemporaryFile() as file:
        with _https_stream(url) as response:
            for chunk in response.iter_bytes():
                digest.update(chunk)
                file.write(chunk)

        if digest.hexdigest() != sha256.lower():
            raise ValueError(f"SHA-256 mismatch for {url}")
        file.seek(0)
        yield file
