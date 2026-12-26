"""The command line: the list of subcommands, unknown ones and missing extras."""

from __future__ import annotations

import importlib

import pytest

from astilbe import cli


def test_the_command_lists_and_refuses(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as listed:
        cli.main(["--help"])
    printed = capsys.readouterr().out
    assert listed.value.code == 0 and all(name in printed for name in cli.COMMANDS)

    with pytest.raises(SystemExit) as unknown:
        cli.main(["no-such-step"])
    assert unknown.value.code == 2


def test_every_subcommand_names_an_existing_function() -> None:
    for module, function, _ in cli.COMMANDS.values():
        if module == "astilbe.evaluation.benchmark":
            pytest.importorskip("mteb")
        assert callable(getattr(importlib.import_module(module), function))


def test_a_missing_extra_is_named(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def missing(name: str) -> None:
        raise ModuleNotFoundError("No module named 'mteb'", name="mteb")

    monkeypatch.setattr(cli.importlib, "import_module", missing)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["mteb"])

    assert stopped.value.code == 2 and 'pip install "astilbe[eval]"' in capsys.readouterr().err
