"""再生時間の上限の検査（モデルは使わない。FLAC/OGG は偽の soundfile で長さを返す）。"""
import struct
import sys
import types
import wave

import pytest

from bass_tab import cli, separate

MAGIC = {".flac": b"fLaC", ".ogg": b"OggS"}


@pytest.fixture
def separated(monkeypatch):
    """分離まで進んだかを記録する（進んだら、そこで打ち切る）。"""
    calls = []

    def fake_separate(*a, **kw):
        calls.append(a)
        raise separate.SeparationError("テストはここまで")

    monkeypatch.setattr(separate, "separate_bass", fake_separate)
    return calls


def _fake_soundfile(monkeypatch, seconds=None, error=None):
    def info(path):
        if error is not None:
            raise error
        return types.SimpleNamespace(frames=int(seconds * 100), samplerate=100)

    monkeypatch.setitem(sys.modules, "soundfile", types.SimpleNamespace(info=info))


def _make(tmp_path, suffix, seconds, monkeypatch, name="song"):
    path = tmp_path / f"{name}{suffix}"
    if suffix == ".wav":
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(100)
            w.writeframes(b"\x00\x00" * int(seconds * 100))
    else:
        path.write_bytes(MAGIC[suffix] + b"\x00" * 64)
        _fake_soundfile(monkeypatch, seconds)
    return str(path)


@pytest.mark.parametrize("suffix", [".wav", ".flac", ".ogg"])
def test_over_limit_is_rejected_before_separation(tmp_path, monkeypatch, separated, capsys, suffix):
    path = _make(tmp_path, suffix, 61, monkeypatch)
    assert cli.main([path, "--max-duration-min", "1"]) == cli.EXIT_INPUT_FILE
    assert "音源が長すぎます" in capsys.readouterr().err
    assert separated == []


@pytest.mark.parametrize("suffix", [".wav", ".flac", ".ogg"])
def test_within_limit_reaches_separation(tmp_path, monkeypatch, separated, suffix):
    path = _make(tmp_path, suffix, 60, monkeypatch)
    assert cli.main([path, "--max-duration-min", "1"]) == cli.EXIT_PROCESSING_FAILED
    assert len(separated) == 1


def test_wav_with_unfinished_data_size_uses_real_length(tmp_path, monkeypatch, separated):
    # ffmpeg のパイプ出力のように、data 長が 0xFFFFFFFF のまま残った WAV
    path = _make(tmp_path, ".wav", 1, monkeypatch)
    with open(path, "r+b") as f:
        offset = f.read().index(b"data") + 4
        f.seek(offset)
        f.write(b"\xff\xff\xff\xff")
    assert cli.main([path, "--max-duration-min", "1"]) == cli.EXIT_PROCESSING_FAILED
    assert len(separated) == 1


def test_default_limit_is_30_minutes(tmp_path, monkeypatch, separated):
    path = _make(tmp_path, ".flac", 30 * 60 + 1, monkeypatch)
    assert cli.main([path]) == cli.EXIT_INPUT_FILE
    assert separated == []


def test_segment_is_judged_by_trimmed_length(tmp_path, monkeypatch, separated):
    path = _make(tmp_path, ".wav", 120, monkeypatch)
    args = [path, "--max-duration-min", "1", "--start", "30", "--end", "90"]
    assert cli.main(args) == cli.EXIT_PROCESSING_FAILED
    assert len(separated) == 1


def test_unreadable_length_is_rejected(tmp_path, monkeypatch, separated):
    path = _make(tmp_path, ".ogg", 1, monkeypatch)
    _fake_soundfile(monkeypatch, error=RuntimeError("broken"))
    assert cli.main([path]) == cli.EXIT_INPUT_FILE
    assert separated == []


def test_without_soundfile_warns_and_continues(tmp_path, monkeypatch, separated, capsys):
    path = _make(tmp_path, ".flac", 1, monkeypatch)
    monkeypatch.setitem(sys.modules, "soundfile", None)  # import が ImportError になる
    assert cli.main([path]) == cli.EXIT_PROCESSING_FAILED
    assert cli.WARNING_UNKNOWN_DURATION in capsys.readouterr().err


@pytest.mark.parametrize("suffix", [".wav", ".flac"])
def test_batch_rejects_long_input_before_any_processing(tmp_path, monkeypatch, separated, suffix):
    short = _make(tmp_path, ".wav", 1, monkeypatch, name="short")
    long = _make(tmp_path, suffix, 61, monkeypatch, name="long")
    out = tmp_path / "out"
    out.mkdir()
    assert cli.main([short, long, "-o", str(out), "--max-duration-min", "1"]) == cli.EXIT_INPUT_FILE
    assert separated == []


def _fake_unknown_length(monkeypatch, seconds):
    """ヘッダに長さがなく、順に読むと seconds 秒ある偽の soundfile。"""

    class SoundFile:
        channels = 1

        def __init__(self, path):
            self.left = int(seconds * 100)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def buffer_read_into(self, buffer, dtype):
            read = min(self.left, 1000)
            self.left -= read
            return read

    def info(path):
        return types.SimpleNamespace(frames=2**63 - 1, samplerate=100)

    monkeypatch.setitem(sys.modules, "soundfile", types.SimpleNamespace(info=info, SoundFile=SoundFile))


LIMIT_CASES = [(60, cli.EXIT_PROCESSING_FAILED, 1), (61, cli.EXIT_INPUT_FILE, 0)]


@pytest.mark.parametrize("seconds, code, calls", LIMIT_CASES)
def test_unknown_length_is_counted(tmp_path, monkeypatch, separated, seconds, code, calls):
    path = _make(tmp_path, ".flac", 1, monkeypatch)
    _fake_unknown_length(monkeypatch, seconds)
    assert cli.main([path, "--max-duration-min", "1"]) == code
    assert len(separated) == calls


@pytest.mark.parametrize("seconds, code, calls", LIMIT_CASES)
def test_real_flac_without_total_samples(tmp_path, separated, seconds, code, calls):
    soundfile = pytest.importorskip("soundfile")
    path = tmp_path / "song.flac"
    with soundfile.SoundFile(str(path), "w", samplerate=8000, channels=1, subtype="PCM_16") as f:
        f.buffer_write(b"\x00\x00" * (seconds * 8000), dtype="int16")
    data = bytearray(path.read_bytes())
    data[21] &= 0xF0  # STREAMINFO の総サンプル数（36bit）を 0 にする（パイプ出力と同じ状態）
    data[22:26] = bytes(4)
    path.write_bytes(data)
    assert soundfile.info(str(path)).frames >= 2**62 or soundfile.info(str(path)).frames == 0
    assert cli.main([str(path), "--max-duration-min", "1"]) == code
    assert len(separated) == calls


@pytest.mark.parametrize("format_code, bits", [(1, 16), (3, 32)])
def test_wav_with_zero_data_size_is_rejected(tmp_path, separated, capsys, format_code, bits):
    width = bits // 8
    fmt = struct.pack("<HHIIHH", format_code, 1, 100, 100 * width, width, bits)
    body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + bytes(4) + bytes(61 * 100 * width)
    path = tmp_path / "song.wav"
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    assert cli.main([str(path), "--max-duration-min", "1"]) == cli.EXIT_INPUT_FILE
    assert "長さが書かれていません" in capsys.readouterr().err
    assert separated == []
