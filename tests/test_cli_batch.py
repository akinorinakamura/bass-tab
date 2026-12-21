import wave
from pathlib import Path

import pytest

from bass_tab import cli, separate
from bass_tab.models import Note
from bass_tab.tempo import Tempo


def _make_wav(path: Path) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 800)
    return path


@pytest.fixture
def songs(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    return [_make_wav(d / "a.wav"), _make_wav(d / "b.wav")]


@pytest.fixture
def out_dir(tmp_path):
    d = tmp_path / "out"
    d.mkdir()
    return d


@pytest.fixture(autouse=True)
def mocks(monkeypatch):
    def fake_separate(wav_path, work_dir, max_size_bytes=0):
        out = Path(work_dir) / "bass.wav"
        out.write_bytes(b"x")
        return out

    monkeypatch.setattr(separate, "separate_bass", fake_separate)
    monkeypatch.setattr(
        cli, "transcribe", lambda p, max_size_bytes=None, engine=None, **kw: [Note(start=0.0, duration=0.5, midi=33)]
    )
    monkeypatch.setattr(cli, "detect_tempo", lambda *a, **kw: Tempo(100.0, 0.0))


def test_multiple_inputs_write_separate_files(songs, out_dir, capsys):
    assert cli.main([*map(str, songs), "-o", str(out_dir), "-q"]) == 0
    assert sorted(p.name for p in out_dir.iterdir()) == ["a.txt", "b.txt"]
    assert "成功 2 件、失敗 0 件" in capsys.readouterr().err


def test_mid_format(songs, out_dir):
    assert cli.main([*map(str, songs), "-o", str(out_dir), "--format", "mid", "-q"]) == 0
    assert sorted(p.name for p in out_dir.iterdir()) == ["a.mid", "b.mid"]
    assert (out_dir / "a.mid").read_bytes().startswith(b"MThd")


def test_bad_wav_fails_before_processing(songs, tmp_path, out_dir):
    bad = tmp_path / "in" / "bad.wav"
    bad.write_bytes(b"not a wav")
    code = cli.main([str(songs[0]), str(bad), str(songs[1]), "-o", str(out_dir), "-q"])
    assert code == cli.EXIT_INPUT_FILE
    assert list(out_dir.iterdir()) == []


def test_runtime_failure_does_not_stop_others(songs, out_dir, capsys, monkeypatch):
    calls = []

    def fake_transcribe(p, max_size_bytes=None, engine=None, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return [Note(start=0.0, duration=0.5, midi=33)]

    monkeypatch.setattr(cli, "transcribe", fake_transcribe)
    code = cli.main([*map(str, songs), "-o", str(out_dir), "-q"])
    assert code != 0
    assert sorted(p.name for p in out_dir.iterdir()) == ["b.txt"]
    assert "成功 1 件、失敗 1 件" in capsys.readouterr().err


def test_name_collision_is_error_before_processing(songs, tmp_path, out_dir, capsys):
    other = tmp_path / "other"
    other.mkdir()
    dup = _make_wav(other / "a.wav")
    assert cli.main([str(songs[0]), str(dup), "-o", str(out_dir), "-q"]) == cli.EXIT_OUTPUT_DEST
    assert list(out_dir.iterdir()) == []
    assert "衝突" in capsys.readouterr().err


def test_existing_output_file_fails_before_processing(songs, out_dir, monkeypatch):
    (out_dir / "b.txt").write_text("keep")
    calls = []
    monkeypatch.setattr(cli, "run_pipeline", lambda *a, **kw: calls.append(1))
    code = cli.main([*map(str, songs), "-o", str(out_dir), "-q"])
    assert code == cli.EXIT_OUTPUT_DEST
    assert calls == []
    assert (out_dir / "b.txt").read_text() == "keep"
    assert not (out_dir / "a.txt").exists()


def test_force_overwrites_existing_output(songs, out_dir):
    (out_dir / "b.txt").write_text("keep")
    assert cli.main([*map(str, songs), "-o", str(out_dir), "-q", "--force"]) == 0
    assert (out_dir / "b.txt").read_text() != "keep"


def test_missing_input_fails_before_processing(songs, tmp_path, out_dir, monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "run_pipeline", lambda *a, **kw: calls.append(1))
    code = cli.main([str(songs[0]), str(tmp_path / "nope.wav"), "-o", str(out_dir), "-q"])
    assert code == cli.EXIT_INPUT_FILE
    assert calls == []
    assert list(out_dir.iterdir()) == []


def test_output_dir_missing_or_file(songs, tmp_path, capsys):
    assert cli.main([*map(str, songs), "-o", str(tmp_path / "none")]) == cli.EXIT_OUTPUT_DEST
    f = tmp_path / "file.txt"
    f.write_text("x")
    assert cli.main([*map(str, songs), "-o", str(f)]) == cli.EXIT_OUTPUT_DEST


def test_output_required(songs, capsys):
    assert cli.main([*map(str, songs)]) == cli.EXIT_USAGE
    assert "-o" in capsys.readouterr().err


def test_debug_dir_and_preview_rejected_with_multiple(songs, out_dir, tmp_path, capsys):
    base = [*map(str, songs), "-o", str(out_dir)]
    assert cli.main([*base, "--debug-dir", str(tmp_path / "dbg")]) == cli.EXIT_USAGE
    assert "--debug-dir" in capsys.readouterr().err
    assert cli.main([*base, "--preview", str(tmp_path / "p.wav")]) == cli.EXIT_USAGE
    assert list(out_dir.iterdir()) == []


def test_from_notes_rejected_with_multiple(songs, out_dir, tmp_path, capsys):
    notes = tmp_path / "n.csv"
    notes.write_text("x")
    code = cli.main([*map(str, songs), "--from-notes", str(notes), "--bpm", "100", "-o", str(out_dir)])
    assert code == cli.EXIT_USAGE
    assert "--from-notes" in capsys.readouterr().err
