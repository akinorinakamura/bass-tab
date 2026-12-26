"""pYIN 検出の純粋関数（区切り・音量ゲート）のテスト。librosa は不要。"""
import pytest

from bass_tab.models import Note
from bass_tab.pyin_pitch import gate_mask, has_short_mute, rising_onsets, segment_notes, smooth_midis, split_onsets
from bass_tab.transcribe import transcribe


def _split(midis, rms, onsets):
    kept, _ = segment_notes(midis, rising_onsets(onsets, rms), 0.01, min_duration=0.05)
    return [n.midi for n in kept]


def test_onset_without_volume_rise_does_not_split():
    flat = [1.0] * 40
    decaying = [1.0 - 0.01 * i for i in range(40)]
    small_bump = [1.0] * 20 + [1.1] * 3 + [1.0] * 17
    for rms in (flat, decaying, small_bump):
        assert _split([36] * 40, rms, [20]) == [36]


def test_onset_after_volume_dip_and_rise_splits():
    rms = [1.0] * 17 + [0.7, 0.5, 0.4, 0.4, 0.7] + [1.0] * 18
    assert _split([36] * 40, rms, [20]) == [36, 36]


def test_pitch_change_splits_regardless_of_volume():
    midis = [36] * 20 + [38] * 20
    assert _split(midis, [1.0] * 40, [20]) == [36, 38]
    assert _split(midis, [1.0] * 40, []) == [36, 38]


@pytest.mark.parametrize("f0", [41.2, 110.0])  # E1 は周期が窓より長い
def test_has_short_mute_detects_gap_but_not_steady_tone_or_noise(f0):
    np = pytest.importorskip("numpy")
    sr = 22050
    t = np.arange(sr) / sr
    tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 10))
    center = sr // 2
    assert not has_short_mute(tone, sr, center, f0)
    noisy = tone.copy()
    noisy[center : center + 660] += np.random.default_rng(0).normal(0, 0.3, 660)
    assert not has_short_mute(noisy, sr, center, f0)
    muted = tone.copy()
    muted[center : center + 220] = 0.0  # 約10ms
    assert has_short_mute(muted, sr, center, f0)


def test_has_short_mute_handles_short_or_invalid_input():
    np = pytest.importorskip("numpy")
    assert not has_short_mute(np.ones(10), 22050, 5, 110.0)
    assert not has_short_mute(np.ones(22050), 22050, 100, float("nan"))


def test_split_onsets_keeps_rise_or_short_mute():
    np = pytest.importorskip("numpy")
    sr = 22050
    y = np.sin(2 * np.pi * 110.0 * np.arange(2 * sr) / sr)
    y[80 * 256 : 80 * 256 + 110] *= 0.3  # 80 フレーム目に約5msの浅いミュート
    rms = [1.0] * 40 + [0.5] * 4 + [1.0] * 116  # 44 で音量が上がる
    f0 = [110.0] * 160
    assert split_onsets([44, 80, 120], rms, y, sr, f0) == [44, 80]
    # 基音が分からなければ、ミュートは調べない
    assert split_onsets([80], rms, y, sr, [float("nan")] * 160) == []


def test_rising_onsets_ignores_out_of_range():
    assert rising_onsets([-1, 5], [0.1, 1.0]) == []
    assert rising_onsets([0], []) == []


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
