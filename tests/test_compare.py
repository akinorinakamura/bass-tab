"""compare（正解ノートとの比較）のテスト。ノート列はすべて自作。"""
import sys

import pytest

from bass_tab import cli
from bass_tab.evaluate import Comparison, compare_notes
from bass_tab.models import Note
from bass_tab.notes_io import NotesDocument, write_notes_json


def notes(*items):
    return [Note(start=start, duration=0.4, midi=midi) for start, midi in items]


REFERENCE = notes((0.0, 28), (0.5, 33), (1.0, 38), (1.5, 43))


def test_identical():
    result = compare_notes(REFERENCE, REFERENCE)
    assert result == Comparison(4, 0, 0, 0, 0)
    assert result.precision == result.recall == 1.0


def test_each_kind_of_error():
    # 一致・1オクターブ上・半音上・欠落(1.5)・余分(3.0)
    detected = notes((0.0, 28), (0.5, 45), (1.0, 39), (3.0, 30))
    result = compare_notes(REFERENCE, detected)
    assert result == Comparison(matched=1, octave_errors=1, pitch_errors=1, missed=1, extra=1)
    assert result.precision == result.recall == 0.25


def test_one_detected_note_is_used_only_once():
    result = compare_notes(notes((0.0, 28), (0.04, 28)), notes((0.02, 28)))
    assert result == Comparison(1, 0, 0, 1, 0)


def test_pairs_as_many_as_possible():
    result = compare_notes(notes((0.0, 28), (0.06, 28)), notes((0.04, 28), (0.10, 28)))
    assert result == Comparison(2, 0, 0, 0, 0)


def test_chord_prefers_same_pitch():
    result = compare_notes(notes((0.0, 28), (0.0, 35)), notes((0.0, 35), (0.01, 28)))
    assert result == Comparison(2, 0, 0, 0, 0)


@pytest.mark.parametrize("start, matched", [(1.05, 1), (0.95, 1), (1.051, 0), (0.949, 0)])
def test_tolerance_boundary(start, matched):
    assert compare_notes(notes((1.0, 28)), notes((start, 28))).matched == matched


@pytest.mark.parametrize(
    "reference, detected, expected",
    [([], [], 1.0), (REFERENCE, [], 0.0), ([], REFERENCE, 0.0)],
)
def test_empty(reference, detected, expected):
    result = compare_notes(reference, detected)
    assert result.precision == result.recall == expected


def write_csv(path, items):
    rows = "".join(f"{s},{s + 0.4},{m}\n" for s, m in items)
    path.write_text("start,end,midi\n" + rows, encoding="utf-8")
    return str(path)


def test_cli_csv_and_json_without_models(tmp_path, capsys, monkeypatch):
    for name in ("demucs", "basic_pitch", "librosa"):
        monkeypatch.setitem(sys.modules, name, None)  # import すると失敗する
    reference = tmp_path / "ref.json"
    write_notes_json(reference, NotesDocument(notes((0.0, 28), (0.5, 33)), bpm=120.0))
    detected = write_csv(tmp_path / "det.csv", [(0.0, 28), (0.58, 33)])

    assert cli.main(["compare", str(reference), detected]) == 0
    out = capsys.readouterr().out
    assert "許容差 50ms" in out
    assert "一致: 1 件" in out
    assert "見逃し: 1 件" in out
    assert "余分: 1 件" in out
    assert "適合率: 50.0%" in out

    assert cli.main(["compare", str(reference), detected, "--tolerance", "100"]) == 0
    out = capsys.readouterr().out
    assert "一致: 2 件" in out
    assert "再現率: 100.0%" in out


@pytest.mark.parametrize("broken_first", [True, False])
@pytest.mark.parametrize("name, content", [("bad.csv", "a,b\n1,2\n"), ("bad.json", "{"), ("none.csv", None)])
def test_cli_invalid_file(tmp_path, capsys, broken_first, name, content):
    good = write_csv(tmp_path / "good.csv", [(0.0, 28)])
    bad = tmp_path / name
    if content is not None:
        bad.write_text(content, encoding="utf-8")
    files = [str(bad), good] if broken_first else [good, str(bad)]

    assert cli.main(["compare", *files]) == cli.EXIT_INPUT_FILE
    captured = capsys.readouterr()
    assert ("正解ファイル" if broken_first else "検出ファイル") in captured.err
    assert captured.out == ""


@pytest.mark.parametrize("value", ["-1", "nan", "abc"])
def test_cli_invalid_tolerance(value):
    with pytest.raises(SystemExit) as e:
        cli.build_compare_parser().parse_args(["a.csv", "b.csv", "--tolerance", value])
    assert e.value.code == cli.EXIT_USAGE


def test_result_has_pairs_and_leftovers():
    detected = notes((0.0, 28), (0.5, 45), (1.0, 39), (3.0, 30))
    result = compare_notes(REFERENCE, detected)
    assert result.octave_pairs == ((REFERENCE[1], detected[1]),)
    assert result.pitch_pairs == ((REFERENCE[2], detected[2]),)
    assert result.missed_notes == (REFERENCE[3],)
    assert result.extra_notes == (detected[3],)


def test_cli_details(tmp_path, capsys):
    reference = write_csv(tmp_path / "ref.csv", [(0.0, 28), (0.5, 33), (1.0, 38), (1.5, 43), (4.0, 28)])
    # 入力順に依らず、開始時刻順（組は正解側の時刻）で並ぶ
    detected = write_csv(tmp_path / "det.csv", [(3.0, 30), (1.02, 39), (0.52, 45), (0.0, 28), (4.0, 40)])

    assert cli.main(["compare", reference, detected]) == 0
    summary = capsys.readouterr().out
    assert cli.main(["compare", reference, detected, "--details"]) == 0
    out = capsys.readouterr().out

    assert out.startswith(summary)
    assert out[len(summary):].splitlines() == [
        "違いの一覧（開始時刻順）:",
        "  0.50秒 オクターブ違い: 正解 A1 / 検出 A2",
        "  1.00秒 その他の音程違い: 正解 D2 / 検出 D#2",
        "  1.50秒 見逃し: 正解 G2",
        "  3.00秒 余分: 検出 F#1",
        "  4.00秒 オクターブ違い: 正解 E1 / 検出 E2",
    ]
    assert "オクターブ違い: 2 件" in summary


def test_cli_details_without_differences(tmp_path, capsys):
    path = write_csv(tmp_path / "ref.csv", [(0.0, 28)])
    assert cli.main(["compare", path, path, "--details"]) == 0
    out = capsys.readouterr().out
    assert out.endswith("再現率: 100.0%\n違いはありません\n")
