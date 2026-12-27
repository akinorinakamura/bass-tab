"""notes_clean.csv の bar・beat 列が TAB の小節と一致することのテスト。"""
from __future__ import annotations

import csv

import pytest

from bass_tab import cli, debug_output
from bass_tab.export import note_bar_numbers
from bass_tab.models import Note
from bass_tab.tempo import Tempo

# 間隔が不均一で、一定テンポ（120BPM）からずれていくビート列
UNEVEN_BEATS = [1.0, 1.5, 2.1, 2.8, 3.6, 4.3, 4.9, 5.4, 6.2, 7.1, 7.9, 8.6]


def _rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write(tmp_path, starts, **kwargs):
    path = tmp_path / "n.csv"
    debug_output.write_notes_clean(path, [Note(s, 0.1, 40) for s in starts], bpm=120.0, **kwargs)
    return _rows(path)


@pytest.mark.parametrize("grid", [8, 12, 16])
def test_bar_matches_tab_with_uneven_beats(tmp_path, grid):
    # 小節の境目（3.6秒・6.2秒）の直前の音を含む
    starts = [1.0, 2.0, 3.55, 3.6, 4.9, 6.18, 7.9, 8.6, 9.5]
    rows = _write(tmp_path, starts, offset=1.0, beats=UNEVEN_BEATS, grid=grid)
    expected = note_bar_numbers(starts, 120.0, offset=1.0, beat_times=UNEVEN_BEATS, grid=grid)
    assert [int(r["bar"]) for r in rows] == expected
    assert (rows[5]["bar"], rows[5]["beat"]) == ("3", "1.00")  # 境目の直前は次の小節に丸まる


def test_bar_is_positive_with_notes_before_first_beat(tmp_path):
    starts = [0.2, 1.0, 3.6]
    rows = _write(tmp_path, starts, beats=UNEVEN_BEATS)
    assert [int(r["bar"]) for r in rows] == note_bar_numbers(starts, 120.0, beat_times=UNEVEN_BEATS)
    assert [int(r["bar"]) for r in rows] == [1, 2, 3]


def test_beat_origin_is_applied(tmp_path):
    rows = _write(tmp_path, [2.1, 4.9], beats=UNEVEN_BEATS, beat_origin=2)
    assert [(r["bar"], r["beat"]) for r in rows] == [("1", "1.00"), ("2", "1.00")]


def test_shift_uses_only_notes_placed_in_tab(tmp_path):
    # 0.2秒の音は割り当てできず TAB に置かれないので、ずらし量に含めない
    rows = _write(tmp_path, [0.2, 1.0, 3.6], beats=UNEVEN_BEATS, placed_starts=[1.0, 3.6])
    assert [(r["bar"], r["beat"]) for r in rows] == [("1", "1.00"), ("1", "1.00"), ("2", "1.00")]


@pytest.mark.parametrize("grid", [8, 12, 16])
def test_cli_debug_csv_matches_trimmed_tab(tmp_path, monkeypatch, bass_wav, grid):
    notes = [Note(4.9, 0.3, 40), Note(8.6, 0.3, 45)]
    monkeypatch.setattr(cli, "transcribe", lambda *a, **kw: list(notes))
    monkeypatch.setattr(cli, "detect_tempo", lambda *a, **kw: Tempo(120.0, 1.0, tuple(UNEVEN_BEATS)))
    debug_dir, out = tmp_path / "debug", tmp_path / "out.txt"
    args = [str(bass_wav), "--no-separate", "--first-beat", "1.0", "--grid", str(grid), "--trim"]
    assert cli.main([*args, "--debug-dir", str(debug_dir), "-o", str(out)]) == 0
    # TAB は先頭の1小節を除いた2小節。一定テンポで計算すると2音目は3小節目になる
    assert out.read_text(encoding="utf-8").splitlines()[1].split() == ["1", "2"]
    assert [r["bar"] for r in _rows(debug_dir / "notes_clean.csv")] == ["1", "2"]
