import sys
import types
import wave

import pytest

from bass_tab.tempo import DEFAULT_BPM, detect_bpm


def _wav(tmp_path):
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 100)
    return p


def _fake_librosa(monkeypatch, tempo_value=None, error=None):
    def beat_track(y, sr):
        if error:
            raise error
        return tempo_value, []

    mod = types.SimpleNamespace(
        load=lambda p, sr=None, mono=True: ([0.0], 8000),
        beat=types.SimpleNamespace(beat_track=beat_track),
    )
    monkeypatch.setitem(sys.modules, "librosa", mod)


def test_detects(tmp_path, monkeypatch):
    _fake_librosa(monkeypatch, 96.0)
    assert detect_bpm(_wav(tmp_path)) == 96.0


def test_failure_falls_back(tmp_path, monkeypatch):
    _fake_librosa(monkeypatch, error=RuntimeError("x"))
    with pytest.warns(UserWarning):
        assert detect_bpm(_wav(tmp_path)) == DEFAULT_BPM


def test_out_of_range_falls_back(tmp_path, monkeypatch):
    _fake_librosa(monkeypatch, 0.0)
    with pytest.warns(UserWarning):
        assert detect_bpm(_wav(tmp_path)) == DEFAULT_BPM


def test_max_size_bytes_is_honored(tmp_path, monkeypatch):
    _fake_librosa(monkeypatch, 96.0)
    wav = _wav(tmp_path)
    size = wav.stat().st_size
    assert detect_bpm(wav, max_size_bytes=size) == 96.0
    with pytest.warns(UserWarning, match="上限"):
        assert detect_bpm(wav, max_size_bytes=size - 1) == DEFAULT_BPM


def test_missing_file_falls_back(tmp_path):
    with pytest.warns(UserWarning):
        assert detect_bpm(tmp_path / "none.wav") == DEFAULT_BPM


def test_detect_tempo_returns_first_beat_offset(tmp_path, monkeypatch):
    from bass_tab.tempo import detect_tempo

    _fake_librosa(monkeypatch, 96.0)
    sys.modules["librosa"].frames_to_time = lambda frames, sr=None: [1.0, 1.6, 2.2]
    t = detect_tempo(_wav(tmp_path))
    assert t.bpm == 96.0
    assert t.offset == 1.0
    assert t.beats == (1.0, 1.6, 2.2)


def test_detect_tempo_offset_falls_back_to_zero(tmp_path, monkeypatch):
    from bass_tab.tempo import detect_tempo

    _fake_librosa(monkeypatch, 96.0)  # frames_to_time が無い → 例外 → オフセット0
    t = detect_tempo(_wav(tmp_path))
    assert (t.bpm, t.offset, t.beats) == (96.0, 0.0, ())
    sys.modules["librosa"].frames_to_time = lambda frames, sr=None: []
    assert detect_tempo(_wav(tmp_path)).offset == 0.0


def test_loads_at_analysis_sample_rate_and_passes_it_on(tmp_path, monkeypatch):
    from bass_tab.audio_load import SAMPLE_RATE
    from bass_tab.tempo import detect_tempo

    calls = {}

    def load(p, sr=None, mono=True):
        calls["load_sr"] = sr
        return [0.0], SAMPLE_RATE

    def beat_track(y, sr):
        calls["beat_sr"] = sr
        return 96.0, [1]

    def frames_to_time(frames, sr=None):
        calls["time_sr"] = sr
        return [1.0]

    mod = types.SimpleNamespace(
        load=load,
        beat=types.SimpleNamespace(beat_track=beat_track),
        frames_to_time=frames_to_time,
    )
    monkeypatch.setitem(sys.modules, "librosa", mod)
    detect_tempo(_wav(tmp_path))
    assert calls == {"load_sr": 22050, "beat_sr": 22050, "time_sr": 22050}
