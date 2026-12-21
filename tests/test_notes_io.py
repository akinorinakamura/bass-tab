import json

import pytest

from bass_tab import cli, debug_output
from bass_tab.audio_input import InputValidationError
from bass_tab.models import Note
from bass_tab.notes_io import NotesDocument, parse_notes_json, read_notes_json, write_notes_json

NOTES = [Note(0.0, 0.5, 33, 0.8), Note(0.5, 0.25, 40)]


def _valid():
    return {
        "version": 1,
        "bpm": 100,
        "time_signature": {"beats_per_bar": 4, "beat_unit": 4},
        "tuning": [28, 33, 38, 43],
        "notes": [{"start": 0.0, "duration": 0.5, "midi": 33}],
    }


def test_round_trip(tmp_path):
    doc = NotesDocument(NOTES, 93.5, 3, 4, (23, 28, 33, 38, 43))
    p = tmp_path / "n.json"
    write_notes_json(p, doc)
    assert read_notes_json(p) == doc
    assert read_notes_json(p).notes[0].confidence == 0.8


@pytest.mark.parametrize(
    "mutate, field",
    [
        (lambda d: d.update(version=2), "version"),
        (lambda d: d.pop("version"), "version"),
        (lambda d: d.pop("bpm"), "bpm"),
        (lambda d: d.update(bpm="fast"), "bpm"),
        (lambda d: d.pop("tuning"), "tuning"),
        (lambda d: d.update(tuning=[43, 28]), "tuning"),
        (lambda d: d["time_signature"].update(beats_per_bar=0), "time_signature.beats_per_bar"),
        (lambda d: d.pop("notes"), "notes"),
        (lambda d: d["notes"][0].pop("midi"), "notes[0].midi"),
        (lambda d: d["notes"][0].update(midi="33"), "notes[0].midi"),
        (lambda d: d["notes"][0].update(midi=True), "notes[0].midi"),
        (lambda d: d["notes"][0].update(duration=0), "notes[0].duration"),
        (lambda d: d["notes"][0].update(confidence=2), "notes[0].confidence"),
        (lambda d: d.update(bpm=10**400), "bpm"),
        (lambda d: d["notes"][0].update(start=10**400), "notes[0].start"),
        (lambda d: d["notes"][0].update(duration=10**400), "notes[0].duration"),
        (lambda d: d["notes"][0].update(confidence=10**400), "notes[0].confidence"),
    ],
)
def test_invalid_reports_field(mutate, field):
    d = _valid()
    mutate(d)
    with pytest.raises(InputValidationError) as e:
        parse_notes_json(json.dumps(d))
    assert field in str(e.value)


def test_not_json_and_not_object():
    with pytest.raises(InputValidationError):
        parse_notes_json("{bad")
    with pytest.raises(InputValidationError):
        parse_notes_json("[]")


def test_from_notes_json_matches_csv(tmp_path):
    csv_path = tmp_path / "n.csv"
    json_path = tmp_path / "n.json"
    debug_output.write_notes_clean(csv_path, NOTES)
    write_notes_json(json_path, NotesDocument(NOTES, 100.0))
    out_csv, out_json = tmp_path / "a.txt", tmp_path / "b.txt"
    assert cli.main(["--from-notes", str(csv_path), "--bpm", "100", "-o", str(out_csv), "-q"]) == 0
    assert cli.main(["--from-notes", str(json_path), "--bpm", "100", "-o", str(out_json), "-q"]) == 0
    assert out_csv.read_text(encoding="utf-8") == out_json.read_text(encoding="utf-8")


def test_from_notes_invalid_json_exits_nonzero(tmp_path, capsys):
    p = tmp_path / "n.json"
    d = _valid()
    d["version"] = 9
    p.write_text(json.dumps(d), encoding="utf-8")
    assert cli.main(["--from-notes", str(p), "--bpm", "100", "-q"]) != 0
    assert "version" in capsys.readouterr().err


def test_from_notes_huge_int_exits_nonzero(tmp_path, capsys):
    p = tmp_path / "n.json"
    d = _valid()
    d["bpm"] = 10**400
    p.write_text(json.dumps(d), encoding="utf-8")
    assert cli.main(["--from-notes", str(p), "-q"]) != 0
    assert "bpm" in capsys.readouterr().err


def test_debug_files_include_json(tmp_path):
    d = tmp_path / "dbg"
    debug_output.write_debug_files(d, raw=[], notes=NOTES, bpm=100.0, offset=0.0, unplayable_count=0)
    assert read_notes_json(d / "notes_clean.json").notes == NOTES
