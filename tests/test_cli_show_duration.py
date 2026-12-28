"""--show-duration（音の長さの「=」表示）のCLIテスト。モデルは使わない。"""

import pytest

from bass_tab import cli, debug_output
from bass_tab.models import Note

# bpm=120, 4/4, grid 16 → 1列 0.125秒。3小節目から始め、2音目は小節線をまたぐ
NOTES = [
    Note(start=4.0, duration=0.5, midi=28),
    Note(start=5.75, duration=0.5, midi=33),
    Note(start=6.5, duration=0.125, midi=40),
]


@pytest.fixture(autouse=True)
def forbidden(monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("--from-notes では呼ばれないはず")

    monkeypatch.setattr(cli, "separated_bass", boom)
    monkeypatch.setattr(cli, "transcribe", boom)
    monkeypatch.setattr(cli, "detect_tempo", boom)


def _run(tmp_path, name, *extra):
    csv = tmp_path / "notes_clean.csv"
    debug_output.write_notes_clean(csv, NOTES)
    out = tmp_path / name
    assert cli.main(["--from-notes", str(csv), "--bpm", "120", "-o", str(out), *extra]) == 0
    return out


def _string_rows(text):
    return [line for line in text.splitlines() if "|" in line and not line.startswith("#")]


def test_show_duration_adds_sustain_marks(tmp_path):
    plain = _run(tmp_path, "plain.txt").read_text(encoding="utf-8")
    shown = _run(tmp_path, "shown.txt", "--show-duration").read_text(encoding="utf-8")

    assert "=" not in plain
    assert any("0=======" in row for row in _string_rows(shown))  # 4列ぶんの持続
    assert [len(line) for line in shown.splitlines()] == [len(line) for line in plain.splitlines()]


@pytest.mark.parametrize(
    "extra",
    [
        ["--trim"],
        ["--width", "20"],
        ["--width", "40"],
        ["--timestamps"],
        ["--trim", "--width", "20", "--timestamps"],
    ],
)
def test_show_duration_with_other_options_keeps_row_lengths(tmp_path, extra):
    text = _run(tmp_path, "out.txt", "--show-duration", *extra).read_text(encoding="utf-8")

    assert "=" in text
    blocks = [_string_rows(block) for block in text.split("\n\n")]
    blocks = [rows for rows in blocks if rows]
    assert blocks
    for rows in blocks:
        assert len(rows) == 4
        assert len({len(row) for row in rows}) == 1


def test_show_duration_does_not_change_midi(tmp_path):
    plain = _run(tmp_path, "plain.mid").read_bytes()
    shown = _run(tmp_path, "shown.mid", "--show-duration").read_bytes()

    assert plain == shown


def test_help_describes_show_duration(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])

    assert "--show-duration" in capsys.readouterr().out
