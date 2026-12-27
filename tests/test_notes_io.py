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


BOUNDARY_NOTES = [
    Note(0.0, 0.001, 0, 0.0),  # 0秒開始・最小ピッチ・微小な長さ
    Note(0.001, 0.25, 28, None),
    Note(12.345, 0.5, 127, 1.0),  # 最大ピッチ
    Note(3599.999, 0.001, 60, 0.123),
]


def _assert_notes_close(actual, expected, tol=1e-3):
    assert len(actual) == len(expected)
    for a, e in zip(sorted(actual, key=lambda n: (n.start, n.midi)),
                    sorted(expected, key=lambda n: (n.start, n.midi))):
        assert a.midi == e.midi
        assert a.start == pytest.approx(e.start, abs=tol)
        assert a.duration == pytest.approx(e.duration, abs=tol)
        if e.confidence is None:
            assert a.confidence is None
        else:
            assert a.confidence == pytest.approx(e.confidence, abs=tol)


def test_json_round_trip_boundary_values(tmp_path):
    doc = NotesDocument(BOUNDARY_NOTES, 40.5, 7, 8, (23, 28, 33, 38, 43))
    p = tmp_path / "n.json"
    write_notes_json(p, doc)
    back = read_notes_json(p)
    _assert_notes_close(back.notes, BOUNDARY_NOTES, tol=1e-9)
    assert (back.bpm, back.beats_per_bar, back.beat_unit, back.tuning) == (40.5, 7, 8, (23, 28, 33, 38, 43))


def test_csv_round_trip_boundary_values(tmp_path):
    p = tmp_path / "n.csv"
    debug_output.write_notes_clean(p, BOUNDARY_NOTES)
    _assert_notes_close(debug_output.read_notes_csv(p), BOUNDARY_NOTES)


def test_csv_round_trip_sub_millisecond_note_stays_readable(tmp_path):
    p = tmp_path / "n.csv"
    debug_output.write_notes_clean(p, [Note(1.0, 0.0001, 40)])
    back = debug_output.read_notes_csv(p)
    assert len(back) == 1 and back[0].midi == 40
    assert back[0].start == pytest.approx(1.0, abs=1e-3)
    assert back[0].duration == pytest.approx(0.0001, abs=1e-3)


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


# --- CSV の参考列 bar / beat ---

POS_NOTES = [Note(0.0, 0.4, 33), Note(0.6, 0.4, 40), Note(2.4, 0.4, 38), Note(3.0, 0.4, 35)]


def _csv_rows(p):
    import csv

    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_csv_has_bar_and_beat_columns(tmp_path):
    p = tmp_path / "n.csv"
    # 100BPM・4/4: 1拍=0.6秒、1小節=2.4秒
    debug_output.write_notes_clean(p, POS_NOTES, bpm=100.0)
    rows = _csv_rows(p)
    assert [(r["bar"], r["beat"]) for r in rows] == [("1", "1.00"), ("1", "2.00"), ("2", "1.00"), ("2", "2.00")]


def test_bar_and_beat_for_other_time_signature():
    # 120BPM・6/8: 8分音符1つ=0.25秒、1小節=1.5秒
    assert debug_output.bars_and_beats([1.5], 120.0, 6, 8) == [(2, pytest.approx(1.0))]
    assert debug_output.bars_and_beats([0.5], 120.0, 6, 8, offset=0.5) == [(1, pytest.approx(1.0))]


def test_csv_round_trip_with_bar_beat_columns(tmp_path):
    p = tmp_path / "n.csv"
    debug_output.write_notes_clean(p, POS_NOTES, bpm=100.0)
    _assert_notes_close(debug_output.read_notes_csv(p), POS_NOTES)


def test_csv_with_and_without_bar_beat_read_the_same(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    debug_output.write_notes_clean(a, POS_NOTES, bpm=100.0)
    debug_output.write_notes_clean(b, POS_NOTES)
    assert "bar" not in b.read_text(encoding="utf-8").splitlines()[0]
    assert debug_output.read_notes_csv(a) == debug_output.read_notes_csv(b)


def test_editing_bar_beat_values_does_not_change_result(tmp_path):
    p = tmp_path / "n.csv"
    debug_output.write_notes_clean(p, POS_NOTES, bpm=100.0)
    before = debug_output.read_notes_csv(p)
    lines = p.read_text(encoding="utf-8").splitlines()
    edited = [lines[0]] + [ln.rsplit(",", 2)[0] + ",99,abc" for ln in lines[1:]]
    p.write_text("\n".join(edited) + "\n", encoding="utf-8")
    assert debug_output.read_notes_csv(p) == before
