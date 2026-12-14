"""pYIN 検出の純粋関数（区切り・音量ゲート）のテスト。librosa は不要。"""
import pytest

from bass_tab.models import Note
from bass_tab.pyin_pitch import gate_mask, segment_notes, smooth_midis
from bass_tab.transcribe import transcribe


def test_segment_splits_on_pitch_change_and_onset_and_drops_short():
    hop = 0.01
    midis = [40] * 10 + [None] * 3 + [43] * 13 + [45] * 3 + [47] * 10
    kept, everything = segment_notes(midis, [20], hop, min_duration=0.05)
    assert [n.midi for n in kept] == [40, 43, 43, 47]  # 43 は onset(20) で2つに、45 は短くて捨てる
    assert len(everything) == 5
    assert Note(0.13, 0.07, 43) in [
        Note(round(n.start, 2), round(n.duration, 2), n.midi) for n in everything
    ]


def test_same_pitch_split_by_onset():
    kept, _ = segment_notes([36] * 20, [10], 0.01, min_duration=0.05)
    assert len(kept) == 2 and all(n.midi == 36 for n in kept)
    assert kept[1].start == pytest.approx(0.1)


def test_gate_mask():
    rms = [1.0] * 20 + [0.05] * 5
    assert gate_mask(rms) == [True] * 20 + [False] * 5
    assert gate_mask([0.0, 0.0]) == [False, False]
    assert gate_mask([]) == []


def test_smooth_removes_single_frame_jump():
    assert smooth_midis([40, 40, 52, 40, 40], 3) == [40] * 5


def test_smooth_two_frame_deviation_depends_on_window():
    seq = [40, 40, 40, 52, 52, 40, 40, 40]
    assert smooth_midis(seq, 3) == seq  # 窓幅3では2フレームの別音は保たれる
    assert smooth_midis(seq, 5) == [40] * 8  # 窓幅5では除去される


def test_smooth_fills_short_gap_only():
    assert smooth_midis([40, 40, None, None, None, 40, 40], 1) == [40] * 7
    four = [40, 40, None, None, None, None, 40, 40]
    assert smooth_midis(four, 1) == four
    assert smooth_midis([40, None, 43], 1) == [40, None, 43]  # 前後が違う音程は埋めない


def test_smooth_keeps_repeated_note_split_by_onset():
    out = smooth_midis([40] * 12, 3, onset_frames=[6])
    assert out == [40] * 12
    kept, _ = segment_notes(out, [6], 0.01, min_duration=0.05)
    assert [n.midi for n in kept] == [40, 40]
    # 窓は onset をまたがない（またぐと先頭フレームが前の音 40 に引きずられる）
    midis = [40] * 6 + [52, 52]
    assert smooth_midis(midis, 5, onset_frames=[6]) == midis
    assert smooth_midis(midis, 5)[6] == 40
    # onset を挟む隙間は埋めない
    gap = [40, 40, None, None, 40, 40]
    assert smooth_midis(gap, 1, onset_frames=[4]) == gap


def test_smooth_none_and_empty():
    assert smooth_midis([], 3) == []
    assert smooth_midis([None, None, None], 3) == [None] * 3
    assert smooth_midis([None, 40, 40, 40, None], 3) == [None, 40, 40, 40, None]


def test_unknown_engine_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        transcribe(tmp_path / "x.wav", engine="nope")
