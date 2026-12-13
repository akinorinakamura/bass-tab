import sys
import wave
from pathlib import Path

import pytest

from bass_tab import cli, separate
from bass_tab.models import Note


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "song.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 800)
    return p


@pytest.fixture
def tmp_root(tmp_path, monkeypatch):
    root = tmp_path / "tmproot"
    root.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(root))
    return root


@pytest.fixture
def mocks(monkeypatch):
    calls = {"bpm": 0, "export_bpm": None, "detected": 100.0}

    def fake_separate(wav_path, work_dir, max_size_bytes=0):
        out = Path(work_dir) / "bass.wav"
        out.write_bytes(b"x")
        return out

    def fake_detect(_):
        calls["bpm"] += 1
        return calls["detected"]

    real_export = cli.to_text_tab

    def spy_export(*a, **kw):
        calls["export_bpm"] = kw.get("bpm")
        return real_export(*a, **kw)

    monkeypatch.setattr(separate, "separate_bass", fake_separate)
    monkeypatch.setattr(cli, "transcribe", lambda p: [Note(start=0.0, duration=0.5, midi=33)])
    monkeypatch.setattr(cli, "detect_bpm", fake_detect)
    monkeypatch.setattr(cli, "to_text_tab", spy_export)
    return calls


def test_success_writes_tab_and_cleans_up(wav, tmp_path, tmp_root, mocks):
    out = tmp_path / "out.txt"
    assert cli.main([str(wav), "-o", str(out)]) == 0
    assert "|" in out.read_text(encoding="utf-8")
    assert mocks["export_bpm"] == 100.0
    assert list(tmp_root.iterdir()) == []


def test_stdout_when_no_output(wav, tmp_root, mocks, capsys):
    assert cli.main([str(wav)]) == 0
    assert "|" in capsys.readouterr().out


def test_manual_bpm_skips_detection(wav, tmp_path, tmp_root, mocks):
    assert cli.main([str(wav), "-o", str(tmp_path / "o.txt"), "--bpm", "90"]) == 0
    assert mocks["bpm"] == 0
    assert mocks["export_bpm"] == 90.0


@pytest.mark.parametrize("bad", ["0", "1000", "nan"])
def test_invalid_manual_bpm(wav, tmp_root, mocks, capsys, bad):
    assert cli.main([str(wav), "--bpm", bad]) != 0
    assert "エラー" in capsys.readouterr().err


@pytest.mark.parametrize("bad", [0.0, 5000.0, float("nan")])
def test_bad_detected_bpm_falls_back(wav, tmp_path, tmp_root, mocks, capsys, bad):
    mocks["detected"] = bad
    assert cli.main([str(wav), "-o", str(tmp_path / "o.txt")]) == 0
    assert "警告" in capsys.readouterr().err
    assert mocks["export_bpm"] == cli.DEFAULT_BPM


def test_separation_failure(wav, tmp_root, mocks, monkeypatch, capsys):
    def boom(*a, **kw):
        raise separate.SeparationError("壊れた")

    monkeypatch.setattr(separate, "separate_bass", boom)
    assert cli.main([str(wav)]) == cli.EXIT_SEPARATION_FAILED
    assert "エラー" in capsys.readouterr().err
    assert list(tmp_root.iterdir()) == []


def test_transcription_failure(wav, tmp_root, mocks, monkeypatch, capsys):
    def boom(_):
        raise cli.TranscriptionError("壊れた")

    monkeypatch.setattr(cli, "transcribe", boom)
    assert cli.main([str(wav)]) == cli.EXIT_TRANSCRIPTION_FAILED
    assert "エラー" in capsys.readouterr().err
    assert list(tmp_root.iterdir()) == []


def test_unexpected_exception_in_stage(wav, tmp_root, mocks, monkeypatch, capsys):
    def boom(_):
        raise RuntimeError("x")

    monkeypatch.setattr(cli, "transcribe", boom)
    assert cli.main([str(wav)]) != 0
    assert "エラー" in capsys.readouterr().err
    assert list(tmp_root.iterdir()) == []


def test_detect_bpm_exception_is_reported(wav, tmp_root, mocks, monkeypatch, capsys):
    def boom(_):
        raise RuntimeError("x")

    monkeypatch.setattr(cli, "detect_bpm", boom)
    assert cli.main([str(wav)]) != 0
    assert "エラー" in capsys.readouterr().err
    assert list(tmp_root.iterdir()) == []


def test_gp_output_writes_file(wav, tmp_path, tmp_root, mocks):
    pytest.importorskip("guitarpro")
    out = tmp_path / "out.gp"
    assert cli.main([str(wav), "-o", str(out)]) == 0
    assert out.stat().st_size > 0


def test_gp_missing_dependency_exits_nonzero(wav, tmp_path, tmp_root, mocks, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "guitarpro", None)
    out = tmp_path / "out.gp"
    assert cli.main([str(wav), "-o", str(out)]) == cli.EXIT_MISSING_DEPENDENCY
    assert "PyGuitarPro" in capsys.readouterr().err
    assert not out.exists()


def test_gp_oserror_is_output_failed(wav, tmp_path, tmp_root, mocks, monkeypatch, capsys):
    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(cli, "to_gp", boom)
    assert cli.main([str(wav), "-o", str(tmp_path / "out.gp")]) == cli.EXIT_OUTPUT_FAILED
    assert "書き込めません" in capsys.readouterr().err
