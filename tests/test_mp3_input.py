"""MP3入力のテスト（合成したバイト列と偽の soundfile を使う。モデルは使わない）。"""
import sys
import types

import pytest

from bass_tab import cli, separate
from bass_tab.audio_input import InputValidationError, audio_duration_seconds, validate_audio_path
from bass_tab.models import Note
from bass_tab.tempo import Tempo

ID3_MP3 = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\xff\xfb\x90\x00" + b"\x00" * 64
BARE_MP3 = b"\xff\xfb\x90\x00" + b"\x00" * 64
RATE = 100


def _fake_soundfile(monkeypatch, seconds, header_seconds=None, error=None):
    """順に読むと seconds 秒ある偽の soundfile。header_seconds はヘッダーが示す長さ。"""

    class SoundFile:
        channels = 1

        def __init__(self, path):
            self.left = int(seconds * RATE)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def buffer_read_into(self, buffer, dtype):
            read = min(self.left, 1000)
            self.left -= read
            return read

    def info(path):
        if error is not None:
            raise error
        claimed = seconds if header_seconds is None else header_seconds
        return types.SimpleNamespace(frames=int(claimed * RATE), samplerate=RATE)

    monkeypatch.setitem(sys.modules, "soundfile", types.SimpleNamespace(info=info, SoundFile=SoundFile))


@pytest.fixture
def mp3(tmp_path):
    path = tmp_path / "song.mp3"
    path.write_bytes(ID3_MP3)
    return path


@pytest.fixture
def separated(monkeypatch):
    calls = []

    def fake_separate(*a, **kw):
        calls.append(a)
        raise separate.SeparationError("テストはここまで")

    monkeypatch.setattr(separate, "separate_bass", fake_separate)
    return calls


@pytest.mark.parametrize("name", ["a.mp3", "A.MP3"])
@pytest.mark.parametrize("data", [ID3_MP3, BARE_MP3, b"\xff\xf3\x90\x00" + b"\x00" * 8])
def test_mp3_header_accepted(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    assert validate_audio_path(path) == path.resolve()


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"ID3",
        b"ID3\x09\x00\x00\x00\x00\x00\x00",  # 未知のバージョン
        b"ID3\x04\x00\x00\x80\x00\x00\x00",  # 長さが不正
        b"RIFF\x00\x00\x00\x00WAVE",
        b"fLaC" + b"\x00" * 16,
        b"\xff\xf1\x50\x80" + b"\x00" * 16,  # AAC (ADTS)
        b"\xff\xfe" + "text".encode("utf-16-le"),  # UTF-16 のテキスト
        b"\xff\xfb\xf0\x00",  # ビットレートが不正
        b"\xff\xfb\x9c\x00",  # サンプルレートが予約値
    ],
)
def test_wrong_content_exits_3(tmp_path, separated, capsys, data):
    path = tmp_path / "a.mp3"
    path.write_bytes(data)
    assert cli.main([str(path)]) == cli.EXIT_INPUT_FILE
    assert "MP3ファイルとして読めません" in capsys.readouterr().err
    assert separated == []


def test_size_limit(mp3, separated):
    with pytest.raises(InputValidationError, match="サイズ"):
        validate_audio_path(mp3, max_size_bytes=10)
    assert cli.main([str(mp3), "--max-size-mb", "0.00001"]) == cli.EXIT_INPUT_FILE
    assert separated == []


@pytest.mark.parametrize("header_seconds", [None, 1])  # ヘッダーが短く偽っていても数えて拒否する
def test_too_long_is_rejected_before_separation(mp3, monkeypatch, separated, capsys, header_seconds):
    _fake_soundfile(monkeypatch, 61, header_seconds)
    assert cli.main([str(mp3), "--max-duration-min", "1"]) == cli.EXIT_INPUT_FILE
    assert "音源が長すぎます" in capsys.readouterr().err
    assert separated == []


@pytest.mark.parametrize("prefix", [b"", b"ID3\x04\x00\x00\x00\x00\x00\x0a" + b"\x00" * 10, b"junk"])
def test_frames_beyond_decoder_length_are_counted(tmp_path, monkeypatch, separated, capsys, prefix):
    # デコーダーが 1 秒で読み終わっても、実際のフレーム（約 61 秒分）で拒否する
    frame = b"\xff\xfb\x90\x00" + b"\x00" * 413  # MPEG1 Layer III 128kbps 44.1kHz
    data = prefix + frame * 2336
    if prefix == b"junk":
        data = frame + data
    path = tmp_path / "forged.mp3"
    path.write_bytes(data)
    _fake_soundfile(monkeypatch, 1)
    assert cli.main([str(path), "--max-duration-min", "1"]) == cli.EXIT_INPUT_FILE
    assert "音源が長すぎます" in capsys.readouterr().err
    assert separated == []


@pytest.mark.parametrize("case", ["no_soundfile","old_libsndfile", "no_audio"])
def test_unreadable_environment_shows_remedy(mp3, monkeypatch, separated, capsys, case):
    if case == "no_soundfile":
        monkeypatch.setitem(sys.modules, "soundfile", None)
    elif case == "old_libsndfile":
        _fake_soundfile(monkeypatch, 1, error=RuntimeError("Format not recognised"))
    else:
        _fake_soundfile(monkeypatch, 0)
    assert cli.main([str(mp3)]) == cli.EXIT_INPUT_FILE
    err = capsys.readouterr().err
    assert "MP3を読み込めません" in err and "ffmpeg -i" in err
    assert "Traceback" not in err
    assert separated == []


def test_demucs_failure_on_mp3_shows_remedy(mp3, tmp_path, monkeypatch):
    def fail(argv):
        raise SystemExit(1)

    monkeypatch.setitem(sys.modules, "demucs.separate", types.SimpleNamespace(main=fail))
    with pytest.raises(separate.SeparationError, match="ffmpeg"):
        separate.separate_bass(mp3, tmp_path)


def test_mp3_input_outputs_tab(mp3, tmp_path, monkeypatch):
    calls = []
    _fake_soundfile(monkeypatch, 2)

    def fake_separate(wav_path, work_dir, max_size_bytes=0):
        calls.append("separate")
        out = tmp_path / "stem.wav"
        out.write_bytes(b"x")
        return out

    def fake_transcribe(path, **kw):
        calls.append("transcribe")
        return [Note(start=0.0, duration=0.5, midi=33)]

    def fake_tempo(path, max_size_bytes=None):
        calls.append("tempo")
        return Tempo(100.0)

    monkeypatch.setattr(separate, "separate_bass", fake_separate)
    monkeypatch.setattr(cli, "transcribe", fake_transcribe)
    monkeypatch.setattr(cli, "detect_tempo", fake_tempo)
    out = tmp_path / "out.txt"
    assert cli.main([str(mp3), "-o", str(out)]) == 0
    assert calls == ["separate", "transcribe", "tempo"]
    assert "|" in out.read_text(encoding="utf-8")


def test_real_mp3_length_ignores_forged_header(tmp_path):
    """実際の libsndfile（MP3対応版のみ）で、Xing ヘッダーの長さを偽っても実際の長さを数えられる。"""
    soundfile = pytest.importorskip("soundfile")
    if "MP3" not in soundfile.available_formats():
        pytest.skip("libsndfile が MP3 に対応していません")

    path = tmp_path / "tone.mp3"
    with soundfile.SoundFile(str(path), "w", samplerate=22050, channels=1, format="MP3") as f:
        f.buffer_write(b"\x00\x00" * (22050 * 10), dtype="int16")
    validate_audio_path(path)
    assert audio_duration_seconds(path) == pytest.approx(10, abs=0.5)
    data = bytearray(path.read_bytes())
    tag = max(data.find(b"Xing"), data.find(b"Info"))
    if tag < 0 or not data[tag + 7] & 1:
        pytest.skip("フレーム数を持つ Xing ヘッダーがありません")
    data[tag + 8 : tag + 12] = (5).to_bytes(4, "big")  # 総フレーム数を 5 と偽る
    path.write_bytes(data)
    assert audio_duration_seconds(path) == pytest.approx(10, abs=0.5)
