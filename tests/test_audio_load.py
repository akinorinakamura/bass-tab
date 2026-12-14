import sys
import types

import numpy as np

from bass_tab import audio_load
from bass_tab.activity import measure_rms, rms_from_samples


def test_stem_is_loaded_once_for_pyin_and_rms(tmp_path, monkeypatch):
    wav = tmp_path / "bass.wav"
    wav.write_bytes(b"x")
    calls = []

    def fake_load(path, sr=None, mono=True):
        calls.append((path, sr))
        return np.ones(22050, dtype=float), 22050

    fake = types.SimpleNamespace(load=fake_load, feature=types.SimpleNamespace(rms=lambda **k: np.ones((1, 5))))
    monkeypatch.setitem(sys.modules, "librosa", fake)
    audio_load.clear_cache()
    y, sr = audio_load.load_mono(wav, 22050)
    rms, hop = measure_rms(wav)
    assert len(calls) == 1
    assert len(rms) == 5 and hop == 512 / 22050
    audio_load.clear_cache()


def test_rms_from_samples_is_pure(monkeypatch):
    fake = types.SimpleNamespace(feature=types.SimpleNamespace(rms=lambda **k: np.array([[0.5, 0.25]])))
    monkeypatch.setitem(sys.modules, "librosa", fake)
    assert rms_from_samples(np.zeros(10), 1000) == ([0.5, 0.25], 0.512)
