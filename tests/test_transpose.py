import pytest

from bass_tab import cli, debug_output
from bass_tab.export import format_header
from bass_tab.models import Note
from bass_tab.transcribe import transpose_notes

NOTES = [Note(start=0.0, duration=0.5, midi=33), Note(start=0.5, duration=0.25, midi=40)]


def test_transpose_shifts_all_midi():
    out, dropped = transpose_notes(NOTES, 2)
    assert [n.midi for n in out] == [35, 42]
    assert dropped == 0
    assert [(n.start, n.duration) for n in out] == [(n.start, n.duration) for n in NOTES]


def test_transpose_zero_is_identity():
    assert transpose_notes(NOTES, 0) == (NOTES, 0)


def test_transpose_drops_out_of_range():
    notes = [Note(0.0, 0.5, 28), Note(0.5, 0.5, 40)]
    out, dropped = transpose_notes(notes, -1)
    assert [n.midi for n in out] == [39]
    assert dropped == 1


def test_transpose_folds_when_enabled():
    notes = [Note(0.0, 0.5, 28)]
    out, dropped = transpose_notes(notes, -1, fold_octave=True)
    assert [n.midi for n in out] == [39]
    assert dropped == 0


def test_header_shows_transpose_only_when_nonzero():
    assert "移調" not in format_header(120)
    assert "移調: +2半音" in format_header(120, transpose=2)
    assert "移調: -3半音" in format_header(120, transpose=-3)


@pytest.fixture
def notes_csv(tmp_path):
    p = tmp_path / "notes_clean.csv"
    debug_output.write_notes_clean(p, NOTES)
    return p


def _run(notes_csv, tmp_path, *extra):
    out = tmp_path / "out.txt"
    code = cli.main(["--from-notes", str(notes_csv), "--bpm", "100", "-o", str(out), "-q", *extra])
    return code, out


def test_cli_without_transpose_unchanged(notes_csv, tmp_path):
    _, plain = _run(notes_csv, tmp_path)
    text = plain.read_text(encoding="utf-8")
    assert "移調" not in text
    plain.unlink()
    _, zero = _run(notes_csv, tmp_path, "--transpose", "0")
    assert zero.read_text(encoding="utf-8") == text


def test_cli_transpose_header(notes_csv, tmp_path):
    code, out = _run(notes_csv, tmp_path, "--transpose", "2")
    assert code == 0
    assert "移調: +2半音" in out.read_text(encoding="utf-8")


@pytest.mark.parametrize("value", ["13", "-13", "1.5", "abc"])
def test_cli_invalid_transpose_exits_2(notes_csv, tmp_path, value):
    with pytest.raises(SystemExit) as e:
        _run(notes_csv, tmp_path, "--transpose", value)
    assert e.value.code == 2
