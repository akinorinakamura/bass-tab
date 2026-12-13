import pytest

from fixtures.synth import make_bass_wav


@pytest.fixture
def bass_wav(tmp_path):
    """E1→A1→D2→G2 を各1拍（120BPM）で鳴らす合成WAV。実行時に生成する。"""
    return make_bass_wav(tmp_path / "synth_bass.wav")
