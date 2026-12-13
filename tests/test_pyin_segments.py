"""pYIN 検出の純粋関数（区切り・音量ゲート）のテスト。librosa は不要。"""
import pytest

from bass_tab.models import Note
from bass_tab.pyin_pitch import gate_mask, segment_notes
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


def test_unknown_engine_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        transcribe(tmp_path / "x.wav", engine="nope")
