"""FLAC / OGG の --start / --end のテスト。soundfile とモデルはモックに置き換える。"""
import sys
import tempfile
import types
import wave
from array import array

import pytest

from bass_tab import cli, separate
from bass_tab.audio_input import trimmed_wav

MAGIC = {".flac": b"fLaC", ".ogg": b"OggS"}
RATE = 100


@pytest.fixture
def tmp_root(tmp_path, monkeypatch):
    root = tmp_path / "tmproot"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


@pytest.fixture
def separated(monkeypatch):
    """分離に渡った WAV の長さ（秒）を記録して、そこで打ち切る。"""
    lengths = []

    def fake_separate(wav_path, *a, **kw):
        with wave.open(str(wav_path), "rb") as w:
            lengths.append(w.getnframes() / w.getframerate())
        raise separate.SeparationError("テストはここまで")

    monkeypatch.setattr(separate, "separate_bass", fake_separate)
    return lengths


def _fake_soundfile(monkeypatch, seconds, header_seconds=None, error=None, channels=1):
    """サンプル値が「フレーム番号/100000」の偽 soundfile。header_seconds はヘッダーが示す長さ。

    戻り値は、読んだ位置（フレーム）の記録。
    """
    reads = []
    n_channels = channels

    class SoundFile:
        samplerate = RATE
        channels = n_channels

        def __init__(self, path):
            self.pos = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def buffer_read_into(self, buffer, dtype):
            if error is not None:
                raise error
            assert dtype == "float32"
            width = 4 * n_channels
            count = min(len(buffer) // width, int(seconds * RATE) - self.pos, 70)
            values = array("f", [(self.pos + i) / 100000 for i in range(count) for _ in range(n_channels)])
            memoryview(buffer)[: count * width] = values.tobytes()
            self.pos += count
            reads.append(self.pos)
            return count

    def info(path):
        claimed = seconds if header_seconds is None else header_seconds
        return types.SimpleNamespace(frames=int(claimed * RATE), samplerate=RATE)

    monkeypatch.setitem(sys.modules, "soundfile", types.SimpleNamespace(info=info, SoundFile=SoundFile))
    return reads


def _make(tmp_path, suffix, name="song"):
    path = tmp_path / f"{name}{suffix}"
    path.write_bytes(MAGIC[suffix] + b"\x00" * 64)
    return path


@pytest.mark.parametrize("suffix", [".flac", ".ogg"])
@pytest.mark.parametrize(
    "extra, length",
    [(["--start", "2", "--end", "5"], 3), (["--start", "4"], 6), (["--end", "1.5"], 1.5)],
)
def test_segment_length_reaches_separation(tmp_path, tmp_root, monkeypatch, separated, suffix, extra, length):
    _fake_soundfile(monkeypatch, 10)
    path = _make(tmp_path, suffix)
    assert cli.main([str(path), *extra]) == cli.EXIT_PROCESSING_FAILED
    assert separated == [pytest.approx(length)]
    assert list(tmp_root.iterdir()) == []


def test_writes_only_the_segment_and_stops_at_end(tmp_path, tmp_root, monkeypatch):
    reads = _fake_soundfile(monkeypatch, 10, channels=2)
    with trimmed_wav(_make(tmp_path, ".flac"), 1, 2) as out:
        with wave.open(str(out), "rb") as w:
            assert (w.getnchannels(), w.getframerate(), w.getnframes()) == (2, RATE, 100)
            samples = array("h", w.readframes(100))
    if sys.byteorder == "big":
        samples.byteswap()
    assert samples[0] == pytest.approx(0.001 * 32767, abs=1)
    assert samples[-1] == pytest.approx(0.00199 * 32767, abs=1)
    assert reads[-1] == 200  # 終了位置より後は読まない
    assert list(tmp_root.iterdir()) == []


@pytest.mark.parametrize(
    "extra",
    [["--start", "5", "--end", "5"], ["--start", "5", "--end", "3"], ["--end", "10.5"], ["--start", "10"]],
)
def test_invalid_range_matches_wav(tmp_path, tmp_root, monkeypatch, separated, capsys, extra):
    wav = tmp_path / "ref.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(10 * RATE * 2))
    assert cli.main([str(wav), *extra]) == cli.EXIT_USAGE
    expected = capsys.readouterr().err
    _fake_soundfile(monkeypatch, 10)
    assert cli.main([str(_make(tmp_path, ".flac")), *extra]) == cli.EXIT_USAGE
    assert capsys.readouterr().err == expected
    assert separated == []
    assert list(tmp_root.iterdir()) == []


@pytest.mark.parametrize("extra", [["--start", "5"], ["--end", "8"]])
def test_audio_shorter_than_header(tmp_path, tmp_root, monkeypatch, separated, extra):
    _fake_soundfile(monkeypatch, 3, header_seconds=10)
    assert cli.main([str(_make(tmp_path, ".ogg")), *extra]) == cli.EXIT_USAGE
    assert separated == []
    assert list(tmp_root.iterdir()) == []


def test_read_error_leaves_no_temp(tmp_path, tmp_root, monkeypatch, separated, capsys):
    _fake_soundfile(monkeypatch, 10, error=RuntimeError("broken"))
    assert cli.main([str(_make(tmp_path, ".flac")), "--start", "1"]) == cli.EXIT_USAGE
    assert "区間の切り出しに失敗しました" in capsys.readouterr().err
    assert separated == []
    assert list(tmp_root.iterdir()) == []


def test_without_soundfile_shows_how_to_install(tmp_path, tmp_root, monkeypatch, separated, capsys):
    monkeypatch.setitem(sys.modules, "soundfile", None)  # import が ImportError になる
    assert cli.main([str(_make(tmp_path, ".flac")), "--start", "1"]) == cli.EXIT_PROCESSING_FAILED
    err = capsys.readouterr().err
    assert "pip install soundfile" in err
    assert "Traceback" not in err
    assert separated == []
    assert list(tmp_root.iterdir()) == []


def test_too_long_segment_is_rejected_before_reading(tmp_path, tmp_root, monkeypatch, separated, capsys):
    reads = _fake_soundfile(monkeypatch, 120)
    args = [str(_make(tmp_path, ".flac")), "--start", "0", "--max-duration-min", "1"]
    assert cli.main(args) == cli.EXIT_INPUT_FILE
    assert "音源が長すぎます" in capsys.readouterr().err
    assert reads == [] and separated == []
    assert list(tmp_root.iterdir()) == []


def test_batch_judges_trimmed_length(tmp_path, tmp_root, monkeypatch, separated):
    _fake_soundfile(monkeypatch, 120)
    songs = [str(_make(tmp_path, ".flac", "a")), str(_make(tmp_path, ".ogg", "b"))]
    out = tmp_path / "out"
    out.mkdir()
    args = [*songs, "-o", str(out), "--start", "30", "--end", "40", "--max-duration-min", "1"]
    assert cli.main(args) == cli.EXIT_PROCESSING_FAILED
    assert separated == [pytest.approx(10)] * 2
    assert list(tmp_root.iterdir()) == []


@pytest.mark.parametrize("suffix, subtype", [(".flac", "PCM_16"), (".ogg", "VORBIS")])
def test_real_soundfile(tmp_path, tmp_root, suffix, subtype):
    soundfile = pytest.importorskip("soundfile")
    path = tmp_path / f"real{suffix}"
    with soundfile.SoundFile(str(path), "w", samplerate=8000, channels=1, subtype=subtype) as f:
        f.buffer_write(bytes(8000 * 3 * 2), dtype="int16")
    with trimmed_wav(path, 0.5, 2) as out:
        with wave.open(str(out), "rb") as w:
            assert w.getnframes() == 12000
    assert list(tmp_root.iterdir()) == []
