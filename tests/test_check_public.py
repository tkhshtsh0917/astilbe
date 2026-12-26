"""The public-content check must find local paths and leave ordinary text alone."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_public", ROOT / "scripts" / "check_public.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def test_a_home_directory_or_a_private_folder_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = load_script()
    monkeypatch.setattr(script, "ROOT", tmp_path)
    (tmp_path / "clean.md").write_text("Run `mise run check`.\nSee /usr/bin and https://example.com/home/.\n")
    # Built from parts, so that this file itself names no local path.
    home, private = "/" + "Users/someone/models", "." + "private/notes"
    (tmp_path / "leaky.md").write_text(f"ok\nsaved to {home}\nand {private}\n")
    (tmp_path / "binary.bin").write_bytes(b"\xff\xfe\x00")

    assert script.local_paths(["clean.md", "leaky.md", "binary.bin"]) == ["leaky.md:2", "leaky.md:3"]


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="the source archive has no Git index")
def test_the_tracked_files_of_this_repository_name_no_local_path() -> None:
    script = load_script()

    assert script.local_paths(script.tracked_files()) == []
