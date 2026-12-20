"""CLI の異常入力・境界値のテスト。Traceback を出さず、非0終了し、日本語のエラーを標準エラーに出すこと。

重いモデルはモックに置き換える（モデルは使わない）。
"""
import re
import wave
from pathlib import Path

import pytest

from bass_tab import cli, separate
from bass_tab.models import Note
from bass_tab.tempo import Tempo

JAPANESE = re.compile(r"[぀-ヿ一-鿿]")


@pytest.fixture(autouse=True)
def mock_models(monkeypatch):
    def fake_separate(wav_path, work_dir, max_size_bytes=0):
        out = Path(work_dir) / "bass.wav"
        out.write_bytes(b"x")
        return out

    monkeypatch.setattr(separate, "separate_bass", fake_separate)
    monkeypatch.setattr(cli, "detect_tempo", lambda p, max_size_bytes=None: Tempo(100.0, 0.0))
    monkeypatch.setattr(
        cli, "transcribe", lambda p, max_size_bytes=None, engine=None, **kw: [Note(start=0.0, duration=0.5, midi=33)]
    )


@pytest.fixture
def wav2(tmp_path):
    """8kHz・モノラル・2秒の無音WAV。"""
    p = tmp_path / "two.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 8000 * 2)
    return p


def _run(capsys, argv):
    """main を呼び、(終了コード, 標準エラー) を返す。argparse の SystemExit も終了コードにする。"""
    try:
        code = cli.main([str(a) for a in argv])
    except SystemExit as e:
        code = e.code
    return code, capsys.readouterr().err


def _assert_clean_error(code, err):
    assert code not in (0, None)
    assert "Traceback" not in err
    assert JAPANESE.search(err), err


def test_nonexistent_input(capsys, tmp_path):
    _assert_clean_error(*_run(capsys, [tmp_path / "missing.wav"]))


def test_directory_as_input(capsys, tmp_path):
    _assert_clean_error(*_run(capsys, [tmp_path]))


def test_non_wav_file(capsys, tmp_path):
    p = tmp_path / "a.wav"
    p.write_text("これはWAVではありません")
    _assert_clean_error(*_run(capsys, [p]))


def test_non_wav_extension(capsys, tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("hello")
    _assert_clean_error(*_run(capsys, [p]))


def test_empty_file(capsys, tmp_path):
    p = tmp_path / "empty.wav"
    p.write_bytes(b"")
    _assert_clean_error(*_run(capsys, [p]))


@pytest.mark.parametrize(
    "extra",
    [
        ["--start", "-1"],
        ["--end", "-1"],
        ["--start", "abc"],
        ["--end", "nan"],
        ["--start", "inf"],
        ["--start", "1", "--end", "1"],
        ["--start", "1.5", "--end", "1"],
        ["--start", "5"],  # 曲の長さ（2秒）より後
        ["--end", "0"],
    ],
    ids=lambda e: " ".join(e),
)
def test_invalid_segment(capsys, wav2, extra):
    _assert_clean_error(*_run(capsys, [wav2, *extra]))


@pytest.mark.parametrize("value", ["0", "-1", "abc", "nan", "inf", "", "1e305", "1048577"])
def test_invalid_max_size_mb(capsys, wav2, value):
    _assert_clean_error(*_run(capsys, [wav2, "--max-size-mb", value]))


def test_file_larger_than_max_size(capsys, wav2):
    _assert_clean_error(*_run(capsys, [wav2, "--max-size-mb", "0.0001"]))


def test_existing_output_without_force(capsys, wav2, tmp_path):
    out = tmp_path / "out.txt"
    out.write_text("既存")
    _assert_clean_error(*_run(capsys, [wav2, "-o", out]))
    assert out.read_text() == "既存"


def test_output_dir_missing(capsys, wav2, tmp_path):
    _assert_clean_error(*_run(capsys, [wav2, "-o", tmp_path / "nodir" / "out.txt"]))


def test_output_is_directory(capsys, wav2, tmp_path):
    _assert_clean_error(*_run(capsys, [wav2, "-o", tmp_path, "--force"]))


def test_output_same_as_input(capsys, wav2):
    _assert_clean_error(*_run(capsys, [wav2, "-o", wav2, "--force"]))
    assert wav2.stat().st_size > 0


@pytest.mark.parametrize(
    "extra",
    [
        ["--bpm", "0"],
        ["--bpm", "-120"],
        ["--bpm", "nan"],
        ["--bpm", "100000"],
        ["--time-signature", "0/4"],
        ["--time-signature", "3/5"],
        ["--time-signature", "abc"],
        ["--grid", "7"],
        ["--strings", "3"],
        ["--tuning", "H9,A1"],
        ["--strings", "5", "--tuning", "E1,A1,D2,G2"],
    ],
    ids=lambda e: " ".join(e),
)
def test_invalid_options(capsys, wav2, extra):
    _assert_clean_error(*_run(capsys, [wav2, *extra]))


def test_from_notes_requires_bpm(capsys, tmp_path):
    p = tmp_path / "notes.csv"
    p.write_text("start,duration,midi\n")
    _assert_clean_error(*_run(capsys, ["--from-notes", p]))


# --- 失敗理由ごとの終了コード（README の表と一致させる） ---


def test_exit_code_usage_error(capsys, wav2):
    code, err = _run(capsys, [wav2, "--bpm", "100", "--time-signature", "abc"])
    assert code == cli.EXIT_USAGE == 2
    _assert_clean_error(code, err)


def test_exit_code_missing_input(capsys, tmp_path):
    code, err = _run(capsys, [tmp_path / "missing.wav"])
    assert code == cli.EXIT_INPUT_FILE == 3
    _assert_clean_error(code, err)


def test_exit_code_invalid_wav(capsys, tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a wav")
    code, err = _run(capsys, [bad])
    assert code == cli.EXIT_INPUT_FILE
    _assert_clean_error(code, err)


def test_exit_code_output_exists_without_force(capsys, wav2, tmp_path):
    out = tmp_path / "out.txt"
    out.write_text("old", encoding="utf-8")
    code, err = _run(capsys, [wav2, "-o", out])
    assert code == cli.EXIT_OUTPUT_DEST == 4
    _assert_clean_error(code, err)
    assert out.read_text(encoding="utf-8") == "old"


def test_exit_code_processing_failure(capsys, wav2, monkeypatch):
    def boom(*a, **k):
        raise separate.SeparationError("壊れた")

    monkeypatch.setattr(separate, "separate_bass", boom)
    code, err = _run(capsys, [wav2])
    assert code == cli.EXIT_PROCESSING_FAILED == 5
    _assert_clean_error(code, err)


def test_exit_code_no_notes_midi_is_processing_failure(capsys, wav2, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "transcribe", lambda p, max_size_bytes=None, engine=None, **kw: [])
    code, err = _run(capsys, [wav2, "-o", tmp_path / "o.mid", "-q"])
    assert code == cli.EXIT_PROCESSING_FAILED
    _assert_clean_error(code, err)


def test_exit_code_no_notes_text_tab_stays_success(capsys, wav2, monkeypatch):
    monkeypatch.setattr(cli, "transcribe", lambda p, max_size_bytes=None, engine=None, **kw: [])
    code, err = _run(capsys, [wav2, "-q"])
    assert code == 0
    assert cli.WARNING_NO_NOTES in err
