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


@pytest.mark.parametrize("shape", ["scalar", "array1", "array0", "list1"])
def test_detects_for_each_tempo_return_shape(tmp_path, monkeypatch, shape):
    np = pytest.importorskip("numpy")
    value = {
        "scalar": 96.0,
        "array1": np.array([96.0]),
        "array0": np.array(96.0),
        "list1": [96.0],
    }[shape]
    _fake_librosa(monkeypatch, value)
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


def _clicks(intervals):
    t, out = 0.0, [0.0]
    for i in intervals:
        t += i
        out.append(t)
    return out


def test_check_tempo_steady_clicks_no_warning():
    from bass_tab.tempo import check_tempo

    check = check_tempo(120.0, _clicks([0.5] * 16))
    assert not check.unstable
    assert check.alternative_bpm is None
    assert not check.should_warn


def test_check_tempo_flags_irregular_beats():
    from bass_tab.tempo import check_tempo

    check = check_tempo(120.0, _clicks([0.4, 0.6] * 8))
    assert check.unstable
    assert check.should_warn


def test_check_tempo_returns_alternative_for_double_and_half():
    from bass_tab.tempo import check_tempo

    assert check_tempo(60.0, _clicks([0.5] * 16)).alternative_bpm == pytest.approx(120.0)
    assert check_tempo(120.0, _clicks([1.0] * 16)).alternative_bpm == pytest.approx(60.0)


def test_check_tempo_too_few_or_invalid_beats_no_warning():
    from bass_tab.tempo import check_tempo

    assert not check_tempo(120.0, [0.0, 0.5]).should_warn
    assert not check_tempo(120.0, [0.0, 0.5, 0.5, 1.0, 1.5]).should_warn


def test_format_tempo_warning_mentions_bpm_option():
    from bass_tab.tempo import check_tempo, format_tempo_warning

    assert format_tempo_warning(check_tempo(120.0, _clicks([0.5] * 8))) == ""
    msg = format_tempo_warning(check_tempo(60.0, _clicks([0.5] * 8)))
    assert "--bpm" in msg and "\n" not in msg
