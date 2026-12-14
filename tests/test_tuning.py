import wave
from pathlib import Path

import pytest

from bass_tab import cli, separate
from bass_tab.fingering import assign_fingering
from bass_tab.models import (
    DROP_D_TUNING,
    FIVE_STRING_TUNING,
    STANDARD_TUNING,
    Note,
    note_name_to_midi,
    parse_tuning,
    string_names_for,
)
from bass_tab.tempo import Tempo


def test_parse_tuning_five_string():
    assert parse_tuning("B0,E1,A1,D2,G2") == (23, 28, 33, 38, 43)


def test_parse_tuning_standard_matches_constant():
    assert parse_tuning("E1,A1,D2,G2") == STANDARD_TUNING


def test_parse_tuning_accepts_spaces_case_and_accidentals():
    assert parse_tuning(" d1, a1 ,D2,G2") == DROP_D_TUNING
    assert note_name_to_midi("F#2") == 42
    assert note_name_to_midi("Bb1") == 34


def test_parse_tuning_presets():
    assert parse_tuning("drop-d") == DROP_D_TUNING
    assert parse_tuning("5string") == FIVE_STRING_TUNING


@pytest.mark.parametrize(
    "bad",
    ["", "E1,,A1", "H1,A1", "E,A", "E1,A", "E1x", "A1,E1", "E1,E1", "E1,A1,D2,G2,", "E99", "E-9"]
    + [",".join(["E1"] * 2)]
    + ["B0,E1,A1,D2,G2,C3,F3,A#3,D4"],
)
def test_parse_tuning_invalid(bad):
    with pytest.raises(ValueError):
        parse_tuning(bad)


def test_string_names_for():
    assert string_names_for(STANDARD_TUNING) == ["G", "D", "A", "E"]
    assert string_names_for(FIVE_STRING_TUNING) == ["G", "D", "A", "E", "B"]
    assert string_names_for(DROP_D_TUNING) == ["G", "D", "A", "D"]


def test_five_string_assigns_b0_as_open_lowest_string():
    result = assign_fingering([Note(0.0, 0.5, 23)], tuning=FIVE_STRING_TUNING)
    assert result.unplayable == []
    assert (result.assignments[0].string, result.assignments[0].fret) == (5, 0)


def test_drop_d_assigns_d1_as_open_lowest_string():
    result = assign_fingering([Note(0.0, 0.5, 26)], tuning=DROP_D_TUNING)
    assert result.unplayable == []
    assert (result.assignments[0].string, result.assignments[0].fret) == (4, 0)


# --- CLI ---


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "song.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 800)
    return p


@pytest.fixture
def cli_mocks(wav, tmp_path, monkeypatch):
    root = tmp_path / "tmproot"
    root.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(root))
    calls = {}

    def fake_separate(wav_path, work_dir, max_size_bytes=0):
        out = Path(work_dir) / "bass.wav"
        out.write_bytes(b"x")
        return out

    def fake_transcribe(p, max_size_bytes=None, engine=None, tuning=STANDARD_TUNING, **kw):
        calls["tuning"] = tuning
        return [Note(0.0, 0.5, 23)]

    monkeypatch.setattr(separate, "separate_bass", fake_separate)
    monkeypatch.setattr(cli, "transcribe", fake_transcribe)
    monkeypatch.setattr(cli, "detect_tempo", lambda *_a, **_k: Tempo(120.0, 0.0))
    monkeypatch.setattr(cli, "measure_rms", lambda *_a, **_k: ([1.0] * 10, 0.1))
    return calls


def test_cli_five_string_shows_b_string_and_no_unplayable(wav, cli_mocks, capsys):
    assert cli.main([str(wav), "--tuning", "B0,E1,A1,D2,G2", "-q"]) == 0
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if "|" in ln]
    assert [ln[0] for ln in lines[:5]] == ["G", "D", "A", "E", "B"]
    assert lines[4].startswith("B|0")
    assert "割当不可" not in out
    assert cli_mocks["tuning"] == FIVE_STRING_TUNING


def test_cli_strings_preset(wav, cli_mocks, capsys):
    assert cli.main([str(wav), "--strings", "5", "-q"]) == 0
    assert cli_mocks["tuning"] == FIVE_STRING_TUNING
    assert "割当不可" not in capsys.readouterr().out


def test_cli_default_is_standard_four_strings(wav, cli_mocks, capsys):
    assert cli.main([str(wav), "-q"]) == 0
    out = capsys.readouterr().out
    assert [ln[0] for ln in out.splitlines() if "|" in ln][:4] == ["G", "D", "A", "E"]
    assert "割当不可" in out  # B0 は標準4弦では弾けない（従来どおり）


@pytest.mark.parametrize(
    "extra",
    [
        ["--tuning", "H1,A1"],
        ["--tuning", "A1,E1"],
        ["--tuning", ""],
        ["--strings", "7"],
        ["--strings", "5", "--tuning", "E1,A1"],
    ],
)
def test_cli_invalid_tuning_exits_2(wav, cli_mocks, capsys, extra):
    assert cli.main([str(wav), *extra]) == 2
    assert "エラー" in capsys.readouterr().err
