"""上限を超える音が、黙って低い音に化けないことのテスト。合成音と本物の librosa を使う。"""
import wave

import pytest

from bass_tab.transcribe import TranscribeStats, transcribe

SR = 22050


def _write_tone(path, np, midi, seconds=1.0):
    freq = 440.0 * 2 ** ((midi - 69) / 12)
    t = np.arange(int(seconds * SR)) / SR
    y = sum(a * np.sin(2 * np.pi * freq * k * t) for k, a in [(1, 1.0), (2, 0.5), (3, 0.25)])
    y *= 0.3 * np.minimum(1.0, t / 0.005) * np.minimum(1.0, (seconds - t) / 0.02)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
    return path


@pytest.mark.slow
@pytest.mark.parametrize("options", [{"max_fret": 12}, {"transpose": 12}])
def test_tone_above_limit_is_not_output_an_octave_down(tmp_path, options):
    np = pytest.importorskip("numpy")
    pytest.importorskip("librosa")
    wav = _write_tone(tmp_path / "bass.wav", np, 60)  # 上限は 55

    stats = TranscribeStats()
    notes = transcribe(wav, stats=stats, **options)
    assert 48 not in [n.midi for n in notes]
    assert stats.out_of_range >= 1
    assert stats.octave_folded == 0

    stats = TranscribeStats()
    notes = transcribe(wav, fold_octave=True, stats=stats, **options)
    assert 48 in [n.midi for n in notes]
    assert stats.octave_folded >= 1
