"""実際の Demucs で分離して bass.wav が出力されることを確認する（CIでは実行しない）。"""
import math
import struct
import wave

import pytest

from bass_tab.separate import separated_bass


@pytest.mark.slow
def test_real_demucs_writes_bass_wav(tmp_path):
    pytest.importorskip("demucs")
    rate = 44100
    src = tmp_path / "sine.wav"
    samples = (int(0.5 * 32767 * math.sin(2 * math.pi * 55.0 * i / rate)) for i in range(rate * 2))
    with wave.open(str(src), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<hh", s, s) for s in samples))

    with separated_bass(src) as bass:
        assert bass.name == "bass.wav"
        with wave.open(str(bass), "rb") as out:
            assert out.getnframes() / out.getframerate() == pytest.approx(2.0, abs=0.1)
