"""Check what the repository publishes: no local paths in tracked files, no secrets in files or history.

    python scripts/check_public.py

Fails on a tracked file that names a home directory or a private folder, on a Betterleaks version
other than the one pinned in mise.toml, and on any finding of Betterleaks in the tracked files or
in the Git history.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = re.compile(r"/Users/[A-Za-z]|/home/[a-z]+/|\.private/|C:\\\\Users")
SELF = "scripts/check_public.py"
SCAN = ["--redact=100", "--no-banner", "--no-color", "--validation=false", "--exit-code=1"]


def tracked_files() -> list[str]:
    """Paths of the files Git tracks or would add."""
    listed = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT)

    return [path for path in listed.decode().splitlines() if (ROOT / path).is_file()]


def local_paths(files: list[str]) -> list[str]:
    """``file:line`` of every line that names a local directory layout."""
    found = []

    for path in files:
        if path in (SELF, ".gitignore"):
            continue
        try:
            lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        found += [f"{path}:{number}" for number, line in enumerate(lines, 1) if LOCAL.search(line)]

    return found


def scan_secrets(files: list[str]) -> None:
    """Run Betterleaks on a copy of the tracked files and on the Git history."""
    expected = tomllib.loads((ROOT / "mise.toml").read_text(encoding="utf-8"))["tools"]["betterleaks"]
    version = subprocess.check_output(["betterleaks", "version"], text=True).strip().removeprefix("v")
    if version != expected:
        sys.exit(f"Betterleaks {expected} required; got {version}. Run mise install.")

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "files"
        for path in files:
            target = stage / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / path).read_bytes())

        subprocess.run(["betterleaks", "dir", str(stage), *SCAN], cwd=stage, check=True)
        has_commits = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True).returncode == 0
        if has_commits:
            subprocess.run(["betterleaks", "git", str(ROOT), "--log-opts=--all --full-history", *SCAN], check=True)


def main() -> None:
    files = tracked_files()
    found = local_paths(files)
    if found:
        sys.exit("Local paths in public files:\n" + "\n".join(found))

    scan_secrets(files)
    print(f"Public content checks passed ({len(files)} files).")


if __name__ == "__main__":
    main()
