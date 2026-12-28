from functools import partial
from hashlib import sha256
from io import BytesIO

import httpx
import numpy as np
import pytest

from drnb import __version__
from drnb.io.dataset import require_new_datasets
from drnb.io.download import download_bytes, download_npy, verified_download


@pytest.fixture
def dataset_server(monkeypatch):
    def serve(request):
        if request.url.path == "/agent":
            return httpx.Response(200, text=request.headers["User-Agent"])
        if request.url.path == "/data":
            return httpx.Response(302, headers={"Location": "/file"})
        if request.url.path == "/downgrade":
            return httpx.Response(302, headers={"Location": "http://example.org/file"})
        if request.url.path == "/file":
            return httpx.Response(200, content=b"dataset")
        if request.url.path in {"/labels", "/objects"}:
            data = BytesIO()
            dtype = object if request.url.path == "/objects" else str
            np.save(data, np.array(["B", "A"], dtype=dtype))
            return httpx.Response(200, content=data.getvalue())
        return httpx.Response(404)

    monkeypatch.setattr(
        httpx, "Client", partial(httpx.Client, transport=httpx.MockTransport(serve))
    )
    return "https://example.org"


def test_download_identifies_drnb(dataset_server):
    agent = download_bytes(dataset_server + "/agent").decode()
    assert agent.startswith(f"drnb/{__version__} ")
    assert "https://github.com/jlmelville/drnb" in agent


def test_download_npy_keeps_string_order_and_rejects_objects(dataset_server):
    np.testing.assert_array_equal(download_npy(dataset_server + "/labels"), ["B", "A"])
    with pytest.raises(ValueError, match="Object arrays"):
        download_npy(dataset_server + "/objects")


def test_download_checks_bytes_before_exposing_a_file(dataset_server):
    url = dataset_server + "/data"
    assert download_bytes(url) == b"dataset"
    with verified_download(url, sha256=sha256(b"dataset").hexdigest()) as file:
        assert file.read() == b"dataset"
    assert file.closed

    with (
        pytest.raises(ValueError, match="SHA-256 mismatch"),
        verified_download(url, sha256=sha256(b"other").hexdigest()),
    ):
        pytest.fail("The reader received an unverified download")


@pytest.mark.parametrize(
    ("path", "error", "message"),
    [("/downgrade", ValueError, "HTTPS"), ("/missing", httpx.HTTPStatusError, "404")],
)
def test_rejects_bad_sources_before_reading(dataset_server, path, error, message):
    with pytest.raises(error, match=message):
        download_bytes(dataset_server + path)
    with (
        pytest.raises(error, match=message),
        verified_download(dataset_server + path, sha256=sha256(b"dataset").hexdigest()),
    ):
        pytest.fail("The reader received a failed download")


def test_preparation_checks_projected_labels_too(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    require_new_datasets("images", "images-pca50")
    (tmp_path / "data").mkdir()
    (tmp_path / "data/images-pca50-target.csv").write_text("label\nold\n")
    with pytest.raises(FileExistsError, match="images-pca50-target"):
        require_new_datasets("images", "images-pca50")
