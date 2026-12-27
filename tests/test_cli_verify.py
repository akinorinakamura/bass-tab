"""bass-tab verify（ノートファイルの弾きやすさ検証）のテスト。"""
import pytest

from bass_tab import cli, debug_output
from bass_tab.models import STANDARD_TUNING, Note
from bass_tab.notes_io import NotesDocument, write_notes_json
from bass_tab.quality import (
    PROBLEM_OUT_OF_RANGE,
    PROBLEM_SHIFT,
    PROBLEM_UNPRESSABLE,
    find_playability_problems,
)

OK_NOTES = [Note(start=0.0, duration=0.5, midi=33), Note(start=0.5, duration=0.25, midi=40)]
# BPM 120・4/4 では 1小節 = 2秒。MIDI 20 は標準4弦の最低音より低い
OUT_OF_RANGE_NOTES = OK_NOTES + [Note(start=4.0, duration=0.5, midi=20)]


@pytest.fixture(autouse=True)
def no_models(monkeypatch, tmp_path):
    def boom(*a, **kw):
        raise AssertionError("verify では呼ばれないはず")

    for name in ("separated_bass", "transcribe", "detect_tempo"):
        monkeypatch.setattr(cli, name, boom)
    # 手元の bass-tab.toml の影響を受けないようにする
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))


def _csv(tmp_path, notes):
    path = tmp_path / "notes.csv"
    debug_output.write_notes_clean(path, notes)
    return str(path)


def _json(tmp_path, notes, bpm=120.0, tuning=STANDARD_TUNING):
    path = tmp_path / "notes.json"
    write_notes_json(path, NotesDocument(notes, bpm=bpm, tuning=tuning))
    return str(path)


def test_ok_csv(tmp_path, capsys):
    assert cli.main(["verify", _csv(tmp_path, OK_NOTES), "--bpm", "120"]) == 0
    assert "問題なし" in capsys.readouterr().out


def test_ok_json_uses_file_bpm(tmp_path, capsys):
    assert cli.main(["verify", _json(tmp_path, OK_NOTES)]) == 0
    assert "問題なし" in capsys.readouterr().out


@pytest.mark.parametrize("make, extra", [(_csv, ["--bpm", "120"]), (_json, [])])
def test_out_of_range_reports_bar(tmp_path, capsys, make, extra):
    code = cli.main(["verify", make(tmp_path, OUT_OF_RANGE_NOTES), *extra])
    out = capsys.readouterr().out
    assert code == cli.EXIT_VERIFY_PROBLEMS
    assert "小節 3（4.00秒）: フレット範囲外の音" in out
    assert "問題なし" not in out


def test_max_fret_and_strings_options(tmp_path):
    path = _csv(tmp_path, [Note(start=0.0, duration=0.5, midi=50)])  # G弦7フレット
    assert cli.main(["verify", path, "--bpm", "120", "--max-fret", "5"]) == cli.EXIT_VERIFY_PROBLEMS
    low = _csv(tmp_path, [Note(start=0.0, duration=0.5, midi=23)])
    assert cli.main(["verify", low, "--bpm", "120", "--strings", "5"]) == 0


def test_json_tuning_is_used(tmp_path):
    path = _json(tmp_path, [Note(start=0.0, duration=0.5, midi=23)], tuning=(23, 28, 33, 38, 43))
    assert cli.main(["verify", path]) == 0


def test_csv_requires_bpm(tmp_path, capsys):
    assert cli.main(["verify", _csv(tmp_path, OK_NOTES)]) == cli.EXIT_USAGE
    assert "--bpm" in capsys.readouterr().err


@pytest.mark.parametrize(
    "name, content",
    [
        ("none.csv", None),
        ("notes.txt", b"x"),
        ("bad.csv", b"start,end,midi\n0,abc,33\n"),
        ("bad.json", b"{"),
        ("binary.csv", b"\xff\xfe\x00"),
    ],
)
def test_missing_or_invalid_file(tmp_path, capsys, name, content):
    path = tmp_path / name
    if content is not None:
        path.write_bytes(content)
    assert cli.main(["verify", str(path), "--bpm", "120"]) == cli.EXIT_INPUT_FILE
    err = capsys.readouterr().err
    assert "エラー" in err
    assert "Traceback" not in err


def test_problem_kinds():
    chord = [Note(0.0, 0.5, 28), Note(0.0, 0.5, 29)]  # どちらもE弦でしか弾けない
    assert [p.kind for p in find_playability_problems(chord)] == [PROBLEM_UNPRESSABLE]
    assert [p.kind for p in find_playability_problems([Note(0.0, 0.5, 20)])] == [PROBLEM_OUT_OF_RANGE]
    jump = [Note(0.0, 0.5, 29), Note(1.0, 0.5, 63)]  # E弦1フレット → G弦20フレット
    assert [(p.kind, p.start) for p in find_playability_problems(jump)] == [(PROBLEM_SHIFT, 1.0)]
    assert find_playability_problems([]) == []


def test_shift_after_rest_is_ok(tmp_path, capsys):
    # E弦1フレット → 休み → G弦20フレット
    path = _csv(tmp_path, [Note(0.0, 0.5, 29), Note(2.0, 0.5, 63)])
    assert cli.main(["verify", path, "--bpm", "120"]) == 0
    assert "問題なし" in capsys.readouterr().out


def _tab_bar_of_fret_20(tab):
    """折り返し・休みのまとめをしないTABから、G弦20フレットがある小節番号を返す。"""
    line = next(l for l in tab.splitlines() if l.startswith("G|"))
    return next(i for i, bar in enumerate(line.split("|")) if "20" in bar)


BEATS = tuple(round(i * 0.6, 1) for i in range(20))


@pytest.mark.parametrize(
    "offset, beats, start, extra, expected",
    [
        (4.0, (), 4.0, [], 1),  # offset のみ（曲頭の無音）
        (1.2, BEATS, 4.8, [], 2),  # beats の途中を小節の頭にする（--first-beat 相当）
        (1.2, BEATS, 4.8, ["--bpm", "120"], 2),  # JSONと同じBPMなら beats を使う
        (1.2, BEATS, 4.8, ["--bpm", "240"], 5),  # 異なるBPMなら offset だけを使う
    ],
)
def test_json_bar_numbers_match_tab(tmp_path, capsys, offset, beats, start, extra, expected):
    # E弦1フレット → G弦20フレット（大きな移動として報告される）
    notes = [Note(start=start, duration=0.5, midi=29), Note(start=start + 0.6, duration=0.5, midi=63)]
    path = tmp_path / "notes.json"
    write_notes_json(path, NotesDocument(notes, bpm=120.0, offset=offset, beats=beats))

    assert cli.main(["--from-notes", str(path), "--width", "1000", "--no-collapse-rests", *extra]) == 0
    tab_bar = _tab_bar_of_fret_20(capsys.readouterr().out)
    assert cli.main(["verify", str(path), *extra]) == cli.EXIT_VERIFY_PROBLEMS
    out = capsys.readouterr().out

    assert tab_bar == expected
    assert f"小節 {tab_bar}（{start + 0.6:.2f}秒）" in out
