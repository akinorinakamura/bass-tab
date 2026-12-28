"""BOM付き（Excel の「CSV UTF-8」など）のノートCSV・JSON・設定TOMLを読めることのテスト。"""
import codecs

import pytest

from bass_tab import cli, debug_output
from bass_tab.config import ConfigError, load_config
from bass_tab.models import Note
from bass_tab.notes_io import NotesDocument, read_notes_json, write_notes_json

NOTES = [Note(start=0.0, duration=0.5, midi=33), Note(start=0.5, duration=0.25, midi=40)]


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    def boom(*a, **kw):
        raise AssertionError("モデルは呼ばれないはず")

    for name in ("separated_bass", "transcribe", "detect_tempo"):
        monkeypatch.setattr(cli, name, boom)
    # 手元の bass-tab.toml の影響を受けないようにする
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))


def add_bom(path):
    path.write_bytes(codecs.BOM_UTF8 + path.read_bytes())
    return path


def bom_csv(tmp_path):
    path = tmp_path / "notes.csv"
    debug_output.write_notes_clean(path, NOTES)
    return add_bom(path)


def test_bom_csv_from_notes(tmp_path):
    out = tmp_path / "out.txt"
    assert cli.main(["--from-notes", str(bom_csv(tmp_path)), "--bpm", "120", "-o", str(out)]) == 0
    assert out.exists()


def test_bom_csv_verify(tmp_path, capsys):
    assert cli.main(["verify", str(bom_csv(tmp_path)), "--bpm", "120"]) == 0
    assert "問題なし" in capsys.readouterr().out


def test_bom_csv_compare(tmp_path):
    path = str(bom_csv(tmp_path))
    assert cli.main(["compare", path, path]) == 0


def test_bom_json(tmp_path):
    path = tmp_path / "notes.json"
    write_notes_json(path, NotesDocument(NOTES, bpm=120.0))
    add_bom(path)
    assert read_notes_json(path).notes == NOTES


def test_bom_config(tmp_path):
    path = tmp_path / "bass-tab.toml"
    path.write_bytes(codecs.BOM_UTF8 + b"grid = 8\r\nmax_fret = 20\r\n")
    assert load_config(path) == {"grid": 8, "max_fret": 20}


def test_undecodable_config_is_config_error(tmp_path):
    path = tmp_path / "bass-tab.toml"
    path.write_bytes("# 設定\ngrid = 8\n".encode("cp932"))
    with pytest.raises(ConfigError, match="UTF-8"):
        load_config(path)
