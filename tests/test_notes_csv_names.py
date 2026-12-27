"""ノートCSVの name（音名）と midi の照合。"""

import pytest

from bass_tab import cli, debug_output
from bass_tab.audio_input import InputValidationError


def _csv(tmp_path, *rows, header="start,end,midi,name"):
    p = tmp_path / "notes.csv"
    p.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return p


def test_mismatch_warns_and_uses_midi(tmp_path, capsys):
    p = _csv(tmp_path, "0.0,0.5,31,A1")
    assert [n.midi for n in debug_output.read_notes_csv(p)] == [31]
    err = capsys.readouterr().err
    assert "2行目" in err and "name=A1（MIDI 33）" in err and "midi=31（G1）" in err
    assert "midi を使う（音を直すときは midi を直すか、midi を空欄にする）" in err


def test_empty_midi_uses_name(tmp_path, capsys):
    p = _csv(tmp_path, "0.0,0.5,,A1", "0.5,1.0,  , Bb1 ")
    assert [n.midi for n in debug_output.read_notes_csv(p)] == [33, 34]
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("row", ["0.0,0.5,,", "0.0,0.5,,H1", "0.0,0.5,,A"])
def test_empty_midi_without_readable_name_is_error(tmp_path, row):
    with pytest.raises(InputValidationError, match="2行目"):
        debug_output.read_notes_csv(_csv(tmp_path, row))


def test_empty_midi_without_name_column_is_error(tmp_path):
    p = _csv(tmp_path, "0.0,0.5,", header="start,end,midi")
    with pytest.raises(InputValidationError, match="2行目"):
        debug_output.read_notes_csv(p)


@pytest.mark.parametrize(
    "header,row",
    [
        ("start,end,midi", "0.0,0.5,33"),
        ("start,end,midi,name", "0.0,0.5,33,"),
        ("start,end,midi,name", "0.0,0.5,33,A1"),
        ("start,end,midi,name", "0.0,0.5,34,Bb1"),
        ("start,end,midi,name", "0.0,0.5,33,?"),
    ],
)
def test_no_warning(tmp_path, capsys, header, row):
    debug_output.read_notes_csv(_csv(tmp_path, row, header=header))
    assert capsys.readouterr().err == ""


def test_many_mismatches_are_summarized(tmp_path, capsys):
    limit = debug_output.MAX_NAME_MISMATCH_LINES
    rows = [f"{i},{i + 0.5},31,A1" for i in range(limit + 3)]
    debug_output.read_notes_csv(_csv(tmp_path, *rows))
    err = capsys.readouterr().err
    assert f"{limit + 3} 行あります" in err
    assert err.count("行目") == limit
    assert "ほか 3 行" in err


def test_from_notes_and_verify_warn_even_when_quiet(tmp_path, capsys):
    p = _csv(tmp_path, "0.0,0.5,31,A1")
    out = tmp_path / "out.txt"
    assert cli.main(["--from-notes", str(p), "--bpm", "100", "-o", str(out), "-q"]) == 0
    from_notes_err = capsys.readouterr().err
    assert cli.main(["verify", str(p), "--bpm", "100"]) == 0
    verify_err = capsys.readouterr().err
    assert "name=A1" in from_notes_err
    assert verify_err in from_notes_err

    same = tmp_path / "same.txt"
    p = _csv(tmp_path, "0.0,0.5,31,G1")
    assert cli.main(["--from-notes", str(p), "--bpm", "100", "-o", str(same), "-q"]) == 0
    assert out.read_text(encoding="utf-8") == same.read_text(encoding="utf-8")
