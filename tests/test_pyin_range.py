"""pYIN の検出音域がチューニングに連動することのテスト。librosa はモック。"""
import sys
import types
import wave

import numpy as np
import pytest

from bass_tab import pyin_pitch
from bass_tab.pyin_pitch import FMAX_MIDI, FMIN_MIDI, RANGE_MARGIN, detect_notes, pyin_range_midi
from bass_tab.transcribe import TranscribeStats, transcribe


def test_pyin_range_midi_follows_tuning_and_defaults_to_none():
    assert pyin_range_midi(None) is None
    assert pyin_range_midi((28, 33, 38, 43), 24) == (FMIN_MIDI, 43 + 24 + RANGE_MARGIN)
    assert pyin_range_midi((1,), 5)[0] == 0  # 負にならない


def test_pyin_range_midi_is_not_narrowed_by_max_fret():
    standard = (28, 33, 38, 43)
    assert pyin_range_midi(standard, 12) == pyin_range_midi(standard, 24)
    assert pyin_range_midi((21,), 12) == (21 - RANGE_MARGIN, FMAX_MIDI)


def _fake_librosa(monkeypatch, midi=40.0, frames=4):
    calls = {}
    lib = types.SimpleNamespace()
    lib.note_to_hz = lambda n: {"B0": 111.0, "G4": 222.0}[n]
    lib.midi_to_hz = lambda m: 1000.0 + m
    lib.hz_to_midi = lambda hz: midi

    def pyin(y, **kw):
        calls.update(kw)
        return np.full(frames, 100.0), np.ones(frames, dtype=bool), None

    lib.pyin = pyin
    lib.feature = types.SimpleNamespace(rms=lambda **kw: np.ones((1, frames)))
    lib.onset = types.SimpleNamespace(onset_detect=lambda **kw: np.array([]))
    monkeypatch.setitem(sys.modules, "librosa", lib)
    return calls


def _run_detect(monkeypatch, **kwargs):
    calls = _fake_librosa(monkeypatch)
    detect_notes(np.zeros(100), 22050, **kwargs)
    return calls


def test_detect_notes_uses_default_range_without_tuning(monkeypatch):
    calls = _run_detect(monkeypatch)
    assert (calls["fmin"], calls["fmax"]) == (111.0, 222.0)


def test_detect_notes_range_comes_from_tuning(monkeypatch):
    calls = _run_detect(monkeypatch, tuning=(21, 50, 55), max_fret=12)
    assert calls["fmin"] == 1000.0 + 21 - RANGE_MARGIN
    assert calls["fmax"] == 1000.0 + 55 + 24 + RANGE_MARGIN


def _run_transcribe(monkeypatch, tmp_path, midi=40.0, **kwargs):
    calls = _fake_librosa(monkeypatch, midi=midi, frames=10)
    monkeypatch.setattr(pyin_pitch, "load_mono", lambda path, sr: (np.zeros(100), sr))
    wav = tmp_path / "bass.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(bytes(200))
    stats = TranscribeStats()
    notes = transcribe(wav, stats=stats, **kwargs)
    return calls, notes, stats


@pytest.mark.parametrize("options", [{"max_fret": 12}, {"transpose": 12}, {"transpose": -12}])
def test_transcribe_options_do_not_narrow_search_range(monkeypatch, tmp_path, options):
    base, _, _ = _run_transcribe(monkeypatch, tmp_path)
    calls, _, _ = _run_transcribe(monkeypatch, tmp_path, **options)
    assert calls["fmax"] >= base["fmax"]
    assert calls["fmin"] <= base["fmin"]


@pytest.mark.parametrize("options", [{"max_fret": 12}, {"transpose": 12}])
def test_note_above_limit_is_counted_not_silently_changed(monkeypatch, tmp_path, options):
    # MIDI 60 は --max-fret 12（上限 55）でも --transpose 12（上限 55）でも音域外
    _, notes, stats = _run_transcribe(monkeypatch, tmp_path, midi=60.0, **options)
    assert notes == []
    assert (stats.out_of_range, stats.octave_folded) == (1, 0)

    _, notes, stats = _run_transcribe(monkeypatch, tmp_path, midi=60.0, fold_octave=True, **options)
    assert [n.midi for n in notes] == [48]
    assert (stats.out_of_range, stats.octave_folded) == (0, 1)
