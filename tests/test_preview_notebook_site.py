import argparse
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_failed_rebuild_waits_for_the_next_edit(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).parents[1])
    from scripts import preview_notebook_site as preview

    monkeypatch.setattr(preview, "REPO_ROOT", tmp_path)
    page = tmp_path / "notebooks" / "index.qmd"
    page.parent.mkdir()
    # Poll once more after each edit without changing the file.
    edits = iter([(100, "broken"), None, (200, "fixed"), None])
    attempts = []

    def poll(_interval):
        edit = next(edits)
        if edit is not None:
            stamp, text = edit
            page.write_text(text, encoding="utf-8")
            os.utime(page, (stamp, stamp))

    def build(_args, _site_dir):
        text = page.read_text(encoding="utf-8")
        attempts.append(text)
        if text == "broken":
            raise subprocess.CalledProcessError(1, ["quarto", "render"])

    monkeypatch.setattr(preview, "time", SimpleNamespace(sleep=poll))
    monkeypatch.setattr(preview, "build_site", build)
    args = argparse.Namespace(poll_interval=1)
    with pytest.raises(StopIteration):
        preview.watch_and_rebuild(args, tmp_path / "_site")

    assert attempts == ["broken", "fixed"]
