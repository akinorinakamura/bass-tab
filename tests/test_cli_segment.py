"""--start / --end（処理区間の指定）のテスト。重いモデルはモックに置き換える。"""
import wave
from pathlib import Path

import pytest

from bass_tab import cli, separate
from bass_tab.audio_input import InputValidationError, trimmed_wav
from bass_tab.models import Note
from bass_tab.tempo import Tempo


@pytest.fixture
def wav10(tmp_path):
    """8kHz・モノラル・10秒の合成WAV（サンプル値は位置が分かるよう増加させる）。"""
    p = tmp_path / "ten.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"".join((i % 30000).to_bytes(2, "little") for i in range(8000 * 10)))
    return p


@pytest.fixture
def tmp_root(tmp_path, monkeypatch):
    root = tmp_path / "tmproot"
    root.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(root))
    return root


def _duration(p):
    with wave.open(str(p), "rb") as w:
        return w.getnframes() / w.getframerate()


@pytest.fixture
def seen(monkeypatch):
    """後段（分離・BPM検出）に渡されたWAVのパスと長さ（秒）を記録する。"""
    record = {"separate": [], "tempo": []}

    def fake_separate(wav_path, work_dir, max_size_bytes=0):
        record["separate"].append((Path(wav_path), _duration(wav_path)))
        out = Path(work_dir) / "bass.wav"
        out.write_bytes(b"x")
        return out

    def fake_detect(p, max_size_bytes=None):
        record["tempo"].append((Path(p), _duration(p)))
        return Tempo(100.0, 0.0)

    monkeypatch.setattr(separate, "separate_bass", fake_separate)
    monkeypatch.setattr(cli, "detect_tempo", fake_detect)
    monkeypatch.setattr(
        cli, "transcribe", lambda p, max_size_bytes=None, engine=None, **kw: [Note(start=0.0, duration=0.5, midi=33)]
    )
    return record


def test_start_end_passes_trimmed_wav(wav10, tmp_root, seen):
    before = wav10.read_bytes()
    assert cli.main([str(wav10), "--start", "2", "--end", "5"]) == 0
    ((sep_path, sep_len),) = seen["separate"]
    ((tempo_path, tempo_len),) = seen["tempo"]
    assert sep_len == pytest.approx(3.0, abs=0.01)
    assert tempo_len == pytest.approx(3.0, abs=0.01)
    assert sep_path != wav10 and tempo_path != wav10
    assert not sep_path.exists()  # 処理後に削除される
    assert list(tmp_root.iterdir()) == []
    assert wav10.read_bytes() == before  # 元のWAVは変更されない


def test_trimmed_wav_starts_at_requested_sample(wav10, tmp_root):
    with trimmed_wav(wav10, 2, 3) as p:
        with wave.open(str(p), "rb") as w:
            assert w.getframerate() == 8000
            assert w.getnframes() == 8000
            first = int.from_bytes(w.readframes(1), "little")
    assert first == 2 * 8000
    assert list(tmp_root.iterdir()) == []


def test_start_only_and_end_only(wav10, tmp_root, seen):
    assert cli.main([str(wav10), "--start", "4"]) == 0
    assert cli.main([str(wav10), "--end", "2.5"]) == 0
    lengths = [length for _, length in seen["separate"]]
    assert lengths[0] == pytest.approx(6.0, abs=0.01)
    assert lengths[1] == pytest.approx(2.5, abs=0.01)


@pytest.mark.parametrize(
    "extra",
    [
        ["--start", "5", "--end", "5"],
        ["--start", "5", "--end", "3"],
        ["--end", "10.5"],
        ["--start", "10"],
    ],
)
def test_invalid_range_exits_2(wav10, tmp_root, seen, extra):
    assert cli.main([str(wav10), *extra]) == 2
    assert seen["separate"] == []
    assert list(tmp_root.iterdir()) == []


@pytest.mark.parametrize("extra", [["--start", "-1"], ["--start", "abc"], ["--end", "nan"], ["--end", "inf"]])
def test_non_numeric_or_negative_exits_2(wav10, tmp_root, seen, extra):
    with pytest.raises(SystemExit) as exc:
        cli.main([str(wav10), *extra])
    assert exc.value.code == 2
    assert seen["separate"] == []


def test_no_range_does_not_trim(wav10, tmp_root, seen, monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("trimmed_wav が呼ばれてはいけない")

    monkeypatch.setattr(cli, "trimmed_wav", boom)
    assert cli.main([str(wav10)]) == 0
    assert seen["separate"][0][0] == wav10.resolve() or seen["separate"][0][0] == wav10


def test_temp_removed_when_pipeline_fails(wav10, tmp_root, seen, monkeypatch):
    def fail(wav_path, work_dir, max_size_bytes=0):
        raise separate.SeparationError("boom")

    monkeypatch.setattr(separate, "separate_bass", fail)
    assert cli.main([str(wav10), "--start", "1", "--end", "2"]) == cli.EXIT_SEPARATION_FAILED
    assert list(tmp_root.iterdir()) == []


def test_trimmed_wav_removed_when_block_raises(wav10, tmp_root):
    with pytest.raises(RuntimeError):
        with trimmed_wav(wav10, 1, 2):
            raise RuntimeError("x")
    assert list(tmp_root.iterdir()) == []


def test_unsupported_format_is_validation_error(tmp_path, tmp_root):
    p = tmp_path / "float.wav"
    # IEEE float(形式コード3)のWAVは標準ライブラリ wave では読めない
    import struct

    fmt = struct.pack("<HHIIHH", 3, 1, 8000, 32000, 4, 32)
    data = b"\x00" * 3200
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(data)) + data
    p.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    with pytest.raises(InputValidationError):
        with trimmed_wav(p, 0, 0.1):
            pass
    assert list(tmp_root.iterdir()) == []
    assert cli.main([str(p), "--start", "0", "--end", "0.1"]) == 2
