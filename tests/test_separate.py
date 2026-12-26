import sys
import types
import wave
from pathlib import Path

import pytest

from bass_tab.audio_input import InputValidationError
from bass_tab.separate import DemucsNotInstalledError, SeparationError, separate_bass, separated_bass


def _make_wav(path):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 100)
    return path


@pytest.fixture
def fake_demucs(monkeypatch):
    calls = []

    def main(argv):
        calls.append(argv)
        out = argv[argv.index("-o") + 1]
        d = Path(out) / "htdemucs" / Path(argv[-1]).stem
        d.mkdir(parents=True)
        (d / "bass.wav").write_bytes(b"RIFF")
        (d / "no_bass.wav").write_bytes(b"RIFF")

    pkg = types.ModuleType("demucs")
    mod = types.ModuleType("demucs.separate")
    mod.main = main
    pkg.separate = mod
    monkeypatch.setitem(sys.modules, "demucs", pkg)
    monkeypatch.setitem(sys.modules, "demucs.separate", mod)
    return calls


def test_demucs_stdout_is_redirected_to_stderr(tmp_path, monkeypatch, capsys):
    """Demucs が print した内容は標準出力に出ず、標準エラーに回る。"""
    wav = _make_wav(tmp_path / "song.wav")
    work = tmp_path / "work"
    work.mkdir()

    def main(argv):
        print("Selected model is a bag of 1 models.")
        out = argv[argv.index("-o") + 1]
        d = Path(out) / "htdemucs" / Path(argv[-1]).stem
        d.mkdir(parents=True)
        (d / "bass.wav").write_bytes(b"RIFF")

    mod = types.ModuleType("demucs.separate")
    mod.main = main
    monkeypatch.setitem(sys.modules, "demucs", types.ModuleType("demucs"))
    monkeypatch.setitem(sys.modules, "demucs.separate", mod)
    separate_bass(wav, work)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Selected model" in captured.err


def test_returns_existing_bass_stem(tmp_path, fake_demucs):
    wav = _make_wav(tmp_path / "song.wav")
    work = tmp_path / "work"
    work.mkdir()
    result = separate_bass(wav, work)
    assert result.name == "bass.wav"
    assert result.is_file()
    assert work in result.parents
    assert "htdemucs" in fake_demucs[0]


def test_demucs_missing_raises_guidance(tmp_path, monkeypatch):
    wav = _make_wav(tmp_path / "song.wav")
    monkeypatch.setitem(sys.modules, "demucs.separate", None)
    with pytest.raises(DemucsNotInstalledError, match=r"pip install bass-tab\[ml\]"):
        separate_bass(wav, tmp_path)


def test_invalid_input_rejected(tmp_path, fake_demucs):
    bad = tmp_path / "song.m4a"
    bad.write_bytes(b"x")
    with pytest.raises(InputValidationError):
        separate_bass(bad, tmp_path)
    assert fake_demucs == []


def test_missing_work_dir(tmp_path, fake_demucs):
    wav = _make_wav(tmp_path / "song.wav")
    with pytest.raises(SeparationError):
        separate_bass(wav, tmp_path / "nope")


def test_missing_output_raises(tmp_path, monkeypatch):
    wav = _make_wav(tmp_path / "song.wav")
    mod = types.ModuleType("demucs.separate")
    mod.main = lambda argv: None
    monkeypatch.setitem(sys.modules, "demucs.separate", mod)
    with pytest.raises(SeparationError):
        separate_bass(wav, tmp_path)


def test_demucs_failure_wrapped(tmp_path, monkeypatch):
    wav = _make_wav(tmp_path / "song.wav")
    mod = types.ModuleType("demucs.separate")

    def boom(argv):
        raise RuntimeError("boom")

    mod.main = boom
    monkeypatch.setitem(sys.modules, "demucs.separate", mod)
    with pytest.raises(SeparationError, match="boom"):
        separate_bass(wav, tmp_path)


def test_context_manager_removes_temp_dir(tmp_path, fake_demucs):
    wav = _make_wav(tmp_path / "song.wav")
    with separated_bass(wav) as stem:
        assert stem.is_file()
        tmp = stem.parents[2]
    assert not tmp.exists()


def test_context_manager_cleans_up_on_error(tmp_path, fake_demucs):
    wav = _make_wav(tmp_path / "song.wav")
    with pytest.raises(ValueError):
        with separated_bass(wav) as stem:
            tmp = stem.parents[2]
            raise ValueError
    assert not tmp.exists()
