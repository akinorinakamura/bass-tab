"""チューニングずれの推定と補正のテスト。librosa はモック。"""
import math
import sys
import types

import numpy as np

from bass_tab.pyin_pitch import detect_notes, estimate_tuning_cents


def _hz(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def _freqs(cents: float, midis=(28, 33, 38, 43), repeat=5) -> list[float]:
    return [_hz(m + cents / 100) for m in midis for _ in range(repeat)]


def test_a440_is_near_zero():
    assert abs(estimate_tuning_cents(_freqs(0))) <= 5


def test_shift_plus_30():
    assert abs(estimate_tuning_cents(_freqs(30)) - 30) <= 5


def test_near_half_semitone_is_stable_across_boundary():
    for c in (-49, -45, 45, 49):
        assert abs(estimate_tuning_cents(_freqs(c)) - c) <= 5
    # 境界をまたいで半々に割れたノイズでも、絶対値は 50 付近のまま
    mixed = _freqs(48) + _freqs(-48)
    assert abs(estimate_tuning_cents(mixed)) >= 45


def test_empty_or_few_frames_return_zero():
    assert estimate_tuning_cents([]) == 0.0
    assert estimate_tuning_cents(_freqs(30, midis=(28,), repeat=3)) == 0.0
    assert estimate_tuning_cents([float("nan"), -1.0, 0.0] * 10) == 0.0


def _run(monkeypatch, f0_hz, notify=None):
    n = len(f0_hz)
    lib = types.SimpleNamespace()
    lib.note_to_hz = lambda n_: 30.0
    lib.midi_to_hz = lambda m: 30.0
    lib.hz_to_midi = lambda hz: 69 + 12 * math.log2(hz / 440.0)
    lib.pyin = lambda y, **kw: (np.array(f0_hz), np.ones(n, dtype=bool), None)
    lib.feature = types.SimpleNamespace(rms=lambda **kw: np.ones((1, n)))
    lib.onset = types.SimpleNamespace(onset_detect=lambda **kw: np.array([]))
    monkeypatch.setitem(sys.modules, "librosa", lib)
    return detect_notes(np.zeros(100), 22050, notify=notify)


def test_detect_notes_rounds_with_correction(monkeypatch, capsys):
    # +30セントずれた E1（MIDI 28）。補正なしでも丸めは合うが、+40 なら補正なしだと 29 になる
    got = []
    notes, _ = _run(monkeypatch, [_hz(28.4)] * 20, lambda m, warning=False: got.append((m, warning)))
    assert [n.midi for n in notes] == [28]
    assert len(got) == 1 and got[0][1] is True and "警告" in got[0][0]
    assert capsys.readouterr().err == ""  # ライブラリは直接出力しない


def test_no_warning_for_small_shift(monkeypatch, capsys):
    got = []
    _run(monkeypatch, [_hz(28.1)] * 20, lambda m, warning=False: got.append(m))
    assert got == []
    assert capsys.readouterr().err == ""
