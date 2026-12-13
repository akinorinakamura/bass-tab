import sys
import types
import wave

import pytest

from bass_tab.models import Note
from bass_tab.transcribe import (
    BasicPitchNotInstalledError,
    TranscriptionError,
    filter_notes,
    transcribe,
)


def _make_wav(path):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 100)
    return path


def _fake_basic_pitch(monkeypatch, events):
    pkg = types.ModuleType("basic_pitch")
    mod = types.ModuleType("basic_pitch.inference")
    mod.predict = lambda path: (None, None, events)
    pkg.inference = mod
    monkeypatch.setitem(sys.modules, "basic_pitch", pkg)
    monkeypatch.setitem(sys.modules, "basic_pitch.inference", mod)


def test_filter_drops_out_of_range():
    notes = [Note(0, 0.5, 27), Note(1, 0.5, 28), Note(2, 0.5, 67), Note(3, 0.5, 90)]
    assert [n.midi for n in filter_notes(notes)] == [28, 67]


def test_filter_drops_short_notes():
    notes = [Note(0, 0.04, 40), Note(1, 0.05, 40), Note(2, 0.3, 40)]
    assert [n.start for n in filter_notes(notes)] == [1, 2]


def test_filter_keeps_chords_and_custom_thresholds():
    notes = [Note(0, 0.5, 40), Note(0, 0.5, 47)]
    assert len(filter_notes(notes)) == 2
    assert filter_notes(notes, max_midi=45) == [Note(0, 0.5, 40)]
    assert filter_notes([Note(0, 0.1, 40)], min_duration=0.2) == []


def test_transcribe_sorted_notes(tmp_path, monkeypatch):
    events = [
        (1.0, 1.5, 40, 0.8, None),
        (0.0, 0.5, 33, 0.9, None),
        (0.0, 0.5, 45, 0.7, None),
        (2.0, 2.01, 40, 0.5, None),  # 短すぎる
        (3.0, 3.5, 100, 0.5, None),  # 音域外
    ]
    _fake_basic_pitch(monkeypatch, events)
    notes = transcribe(_make_wav(tmp_path / "bass.wav"))
    assert notes == [Note(0.0, 0.5, 33), Note(0.0, 0.5, 45), Note(1.0, 0.5, 40)]
    assert [n.start for n in notes] == sorted(n.start for n in notes)


def test_transcribe_not_installed(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "basic_pitch.inference", None)
    with pytest.raises(BasicPitchNotInstalledError, match="pip install"):
        transcribe(_make_wav(tmp_path / "bass.wav"))


def test_transcribe_wraps_model_error(tmp_path, monkeypatch):
    _fake_basic_pitch(monkeypatch, [])
    sys.modules["basic_pitch.inference"].predict = lambda p: 1 / 0
    with pytest.raises(TranscriptionError):
        transcribe(_make_wav(tmp_path / "bass.wav"))
