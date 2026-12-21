"""numpy が無い環境（ml extra なし）でも、ML不要の経路が動くことを確かめる。"""
import importlib
import sys

import pytest

from bass_tab import debug_output
from bass_tab.models import Note

NOTES = [Note(start=0.0, duration=0.5, midi=33), Note(start=0.5, duration=0.25, midi=40)]


@pytest.fixture
def cli_without_numpy(monkeypatch):
    """numpy を import 不可にして bass_tab.cli を読み込み直す。"""
    for name in [m for m in sys.modules if m == "numpy" or m.startswith("numpy.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "numpy", None)
    monkeypatch.delitem(sys.modules, "bass_tab.preview", raising=False)
    monkeypatch.delitem(sys.modules, "bass_tab.cli", raising=False)
    return importlib.import_module("bass_tab.cli")


@pytest.fixture
def notes_csv(tmp_path):
    p = tmp_path / "notes_clean.csv"
    debug_output.write_notes_clean(p, NOTES)
    return p


@pytest.mark.parametrize("flag", ["--help", "--version"])
def test_help_and_version_work(cli_without_numpy, flag, capsys):
    with pytest.raises(SystemExit) as e:
        cli_without_numpy.main([flag])
    assert e.value.code == 0
    assert capsys.readouterr().out


def test_from_notes_works(cli_without_numpy, notes_csv, tmp_path):
    out = tmp_path / "out.txt"
    assert cli_without_numpy.main(["--from-notes", str(notes_csv), "--bpm", "100", "-o", str(out), "-q"]) == 0
    assert out.read_text(encoding="utf-8").strip()


def test_preview_gives_guidance_error(cli_without_numpy, notes_csv, tmp_path, capsys):
    out = tmp_path / "out.txt"
    preview = tmp_path / "preview.wav"
    code = cli_without_numpy.main(
        ["--from-notes", str(notes_csv), "--bpm", "100", "-o", str(out), "--preview", str(preview), "-q"]
    )
    err = capsys.readouterr().err
    assert code == cli_without_numpy.EXIT_PROCESSING_FAILED
    assert "bass-tab[ml]" in err
    assert "Traceback" not in err
    assert not preview.exists()
