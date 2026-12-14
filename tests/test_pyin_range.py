"""pYIN の検出音域がチューニングに連動することのテスト。librosa はモック。"""
import sys
import types

import numpy as np

from bass_tab.pyin_pitch import RANGE_MARGIN, detect_notes, pyin_range_midi


def test_pyin_range_midi_follows_tuning_and_defaults_to_none():
    assert pyin_range_midi(None) is None
    assert pyin_range_midi((28, 33, 38, 43), 24) == (28 - RANGE_MARGIN, 43 + 24 + RANGE_MARGIN)
    assert pyin_range_midi((1,), 5)[0] == 0  # 負にならない


def _run_detect(monkeypatch, **kwargs):
    calls = {}
    lib = types.SimpleNamespace()
    lib.note_to_hz = lambda n: {"B0": 111.0, "G4": 222.0}[n]
    lib.midi_to_hz = lambda m: 1000.0 + m
    lib.hz_to_midi = lambda hz: 40.0

    def pyin(y, **kw):
        calls.update(kw)
        return np.full(4, 100.0), np.ones(4, dtype=bool), None

    lib.pyin = pyin
    lib.feature = types.SimpleNamespace(rms=lambda **kw: np.ones((1, 4)))
    lib.onset = types.SimpleNamespace(onset_detect=lambda **kw: np.array([]))
    monkeypatch.setitem(sys.modules, "librosa", lib)
    detect_notes(np.zeros(100), 22050, **kwargs)
    return calls


def test_detect_notes_uses_default_range_without_tuning(monkeypatch):
    calls = _run_detect(monkeypatch)
    assert (calls["fmin"], calls["fmax"]) == (111.0, 222.0)


def test_detect_notes_range_comes_from_tuning(monkeypatch):
    calls = _run_detect(monkeypatch, tuning=(21, 26, 31), max_fret=12)
    assert calls["fmin"] == 1000.0 + 21 - RANGE_MARGIN
    assert calls["fmax"] == 1000.0 + 31 + 12 + RANGE_MARGIN
