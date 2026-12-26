"""ノートJSONの offset・beats（拍の位置の保存と再現）。"""
import json
import wave

import pytest

from bass_tab import cli, notes_io
from bass_tab.audio_input import InputValidationError
from bass_tab.models import Note
from bass_tab.notes_io import NotesDocument, parse_notes_json, read_notes_json, write_notes_json
from bass_tab.tempo import Tempo

# offset が 0 でなく、拍間隔が揺れるビート列
BEATS = (0.7, 1.2, 1.7, 2.3, 2.9, 3.5, 4.1, 4.7, 5.4)
NOTES = [Note(start=t, duration=0.3, midi=m) for t, m in ((0.7, 33), (1.7, 35), (2.9, 36), (4.7, 38))]


def _doc(**kw):
    return NotesDocument(NOTES, 110.0, **kw)


def _body(path):
    return path.read_text(encoding="utf-8").split("\n", 1)[1]  # ヘッダ行を除く


def _run(tmp_path, args, name):
    out = tmp_path / name
    assert cli.main([*args, "-o", str(out), "-q"]) == 0
    return out


@pytest.mark.parametrize("extra", [[], ["--first-beat", "1.7"]])
def test_from_debug_json_reproduces_tab_body(tmp_path, monkeypatch, extra):
    wav = tmp_path / "in.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x10" * 8000)
    monkeypatch.setattr(cli, "detect_tempo", lambda p, max_size_bytes=None: Tempo(110.0, BEATS[0], BEATS))
    monkeypatch.setattr(cli, "transcribe", lambda p, **kw: list(NOTES))
    monkeypatch.setattr(cli, "find_silent_regions", lambda *a: [])
    dbg = tmp_path / "dbg"

    first = _run(tmp_path, [str(wav), "--no-separate", "--debug-dir", str(dbg), *extra], "first.txt")
    saved = read_notes_json(dbg / "notes_clean.json")
    assert saved.beats == BEATS
    assert saved.offset == (1.7 if extra else 0.7)
    again = _run(tmp_path, ["--from-notes", str(dbg / "notes_clean.json")], "again.txt")
    assert _body(again) == _body(first)


def test_json_round_trip(tmp_path):
    path = tmp_path / "n.json"
    write_notes_json(path, _doc(offset=0.7, beats=BEATS))
    doc = read_notes_json(path)
    assert (doc.offset, doc.beats) == (0.7, BEATS)


def test_json_without_timing_matches_previous_behavior(tmp_path):
    path = tmp_path / "n.json"
    write_notes_json(path, _doc())
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["offset"], data["beats"]
    path.write_text(json.dumps(data), encoding="utf-8")
    out = _run(tmp_path, ["--from-notes", str(path)], "out.txt")
    r = cli.assign_fingering(NOTES)
    expected = cli.to_text_tab(r.assignments, r.unplayable, bpm=110.0, bpm_manual=True)
    assert out.read_text(encoding="utf-8") == expected


@pytest.mark.parametrize(
    "key, value",
    [
        ("offset", -1),
        ("offset", None),
        ("offset", "1"),
        ("offset", True),
        ("offset", float("nan")),
        ("offset", 1e9),
        ("beats", None),
        ("beats", [1.0, 1.0]),
        ("beats", [2.0, 1.0]),
        ("beats", [0.0, float("inf")]),
        ("beats", [-0.5, 1.0]),
        ("beats", [0.0, "1"]),
    ],
)
def test_invalid_timing_exits_3_with_field_name(tmp_path, capsys, key, value):
    path = tmp_path / "n.json"
    write_notes_json(path, _doc())
    data = json.loads(path.read_text(encoding="utf-8"))
    data[key] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["--from-notes", str(path), "-q"]) == cli.EXIT_INPUT_FILE
    assert f"ノートJSON {key}" in capsys.readouterr().err


def test_too_many_beats_rejected(monkeypatch):
    monkeypatch.setattr(notes_io, "MAX_BEATS", 2)
    text = notes_io.notes_to_json_text(_doc(beats=(0.0, 1.0, 2.0)))
    with pytest.raises(InputValidationError, match="beats"):
        parse_notes_json(text)


def test_different_bpm_drops_beats_and_keeps_offset(tmp_path, capsys):
    path = tmp_path / "n.json"
    write_notes_json(path, _doc(offset=0.7, beats=BEATS))
    out = _run(tmp_path, ["--from-notes", str(path), "--bpm", "100"], "out.txt")
    assert "beats は使わず" in capsys.readouterr().err
    r = cli.assign_fingering(NOTES)
    expected = cli.to_text_tab(r.assignments, r.unplayable, bpm=100.0, offset=0.7, bpm_manual=True)
    assert out.read_text(encoding="utf-8") == expected


def test_same_bpm_keeps_beats_without_warning(tmp_path, capsys):
    path = tmp_path / "n.json"
    write_notes_json(path, _doc(offset=0.7, beats=BEATS))
    a = _run(tmp_path, ["--from-notes", str(path)], "a.txt")
    b = _run(tmp_path, ["--from-notes", str(path), "--bpm", "110"], "b.txt")
    assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8")
    assert "警告" not in capsys.readouterr().err
