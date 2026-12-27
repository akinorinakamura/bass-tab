"""--no-separate --debug-dir で保存する bass.wav が、入力の形式に関係なく本物の WAV になること。"""
from __future__ import annotations

import os

import pytest

from bass_tab import cli
from bass_tab.audio_input import validate_audio_path
from bass_tab.debug_output import save_bass_wav
from bass_tab.models import Note
from bass_tab.tempo import Tempo

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")

RATE = 22050


def _write_audio(path):
    tone = 0.5 * np.sin(2 * np.pi * 55 * np.arange(RATE) / RATE)
    sf.write(str(path), np.column_stack([tone, tone]), RATE)
    return path


@pytest.mark.parametrize("suffix", [".flac", ".ogg"])
def test_no_separate_saves_real_wav_that_can_be_reused(suffix, tmp_path, monkeypatch):
    source = _write_audio(tmp_path / f"song{suffix}")
    before = source.read_bytes()
    monkeypatch.setattr(cli, "transcribe", lambda p, **kw: [Note(start=0.0, duration=0.5, midi=33)])
    monkeypatch.setattr(cli, "detect_tempo", lambda p, max_size_bytes=None: Tempo(100.0, 0.0))
    d = tmp_path / "dbg"

    assert cli.main([str(source), "--no-separate", "--debug-dir", str(d), "-o", str(tmp_path / "o.txt")]) == 0

    saved = d / "bass.wav"
    assert validate_audio_path(saved) == saved.resolve()
    info = sf.info(str(saved))
    assert (info.format, info.channels, info.samplerate, info.frames) == ("WAV", 1, RATE, RATE)
    assert source.read_bytes() == before
    assert cli.main([str(saved), "--no-separate", "-o", str(tmp_path / "again.txt")]) == 0


def test_conversion_failure_is_oserror_and_leaves_no_file(tmp_path):
    source = tmp_path / "broken.flac"
    source.write_bytes(b"fLaC broken")
    d = tmp_path / "dbg"
    with pytest.raises(OSError):
        save_bass_wav(d, source)
    assert not (d / "bass.wav").exists()


def test_conversion_does_not_overwrite_hardlinked_input(tmp_path):
    source = _write_audio(tmp_path / "song.flac")
    before = source.read_bytes()
    d = tmp_path / "dbg"
    d.mkdir()
    os.link(source, d / "bass.wav")
    save_bass_wav(d, source)
    assert source.read_bytes() == before
    assert sf.info(str(d / "bass.wav")).format == "WAV"
