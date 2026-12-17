"""The package imports and its version matches the project file."""

from __future__ import annotations

import tomllib
from pathlib import Path

import astilbe


def test_the_version_matches_the_project_file() -> None:
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))

    assert astilbe.__version__ == project["project"]["version"]
