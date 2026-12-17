import contextlib
import itertools
import wave

import pytest

from bass_tab import cli, debug_output
from bass_tab.debug_output import format_timings
from bass_tab.models import Note
from bass_tab.tempo import Tempo

NOTES = [Note(start=0.0, duration=0.5, midi=33)]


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
def pipeline(monkeypatch, wav):
    """モデルを使わないパイプライン。時計は呼ぶたびに 2.0 秒進む（実時間に依存しない）。"""

    @contextlib.contextmanager
    def fake_separated(path, max_size_bytes=None):
        yield wav

    ticks = itertools.count(0, 2)
    monkeypatch.setattr(cli, "_clock", lambda: float(next(ticks)))
    monkeypatch.setattr(cli, "separated_bass", fake_separated)
    monkeypatch.setattr(cli, "transcribe", lambda p, max_size_bytes=None, engine=None, **kw: list(NOTES))
    monkeypatch.setattr(cli, "detect_tempo", lambda p, max_size_bytes=None: Tempo(100.0, 0.0))


def _timing_lines(err):
    return [line for line in err.splitlines() if "合計" in line]


def test_format_timings_empty():
    assert format_timings({}) == ""


def test_format_timings_rounds_to_one_decimal():
    assert format_timings({"分離": 0.04, "運指": 0.26}) == "分離 0.0秒 / 運指 0.3秒 / 合計 0.3秒"


def test_format_timings_over_one_minute():
    text = format_timings({"分離": 83.2, "音程検出": 12.1, "BPM": 1.4, "運指": 0.3})
    assert text == "分離 83.2秒 / 音程検出 12.1秒 / BPM 1.4秒 / 運指 0.3秒 / 合計 97.0秒"


def test_summary_shows_each_stage_on_one_line(wav, tmp_path, pipeline, capsys):
    assert cli.main([str(wav), "-o", str(tmp_path / "o.txt")]) == 0
    lines = _timing_lines(capsys.readouterr().err)
    assert lines == ["処理時間: 分離 2.0秒 / 音程検出 2.0秒 / BPM 2.0秒 / 運指 2.0秒 / 合計 8.0秒"]


def test_quiet_hides_timings(wav, tmp_path, pipeline, capsys):
    assert cli.main([str(wav), "-o", str(tmp_path / "o.txt"), "-q"]) == 0
    assert "合計" not in capsys.readouterr().err


def test_no_separate_and_bpm_skip_stages(wav, tmp_path, pipeline, capsys):
    assert cli.main([str(wav), "-o", str(tmp_path / "o.txt"), "--no-separate", "--bpm", "100"]) == 0
    line = _timing_lines(capsys.readouterr().err)[0]
    assert "分離" not in line and "BPM" not in line
    assert "音程検出" in line and "運指" in line


def test_from_notes_shows_only_fingering(tmp_path, pipeline, capsys):
    csv_path = tmp_path / "notes.csv"
    debug_output.write_notes_clean(csv_path, NOTES)
    assert cli.main(["--from-notes", str(csv_path), "--bpm", "100", "-o", str(tmp_path / "o.txt")]) == 0
    line = _timing_lines(capsys.readouterr().err)[0]
    assert line == "処理時間: 運指 2.0秒 / 合計 2.0秒"


def test_debug_summary_file_has_timings(wav, tmp_path, pipeline):
    d = tmp_path / "dbg"
    assert cli.main([str(wav), "--debug-dir", str(d), "-o", str(tmp_path / "o.txt")]) == 0
    summary = (d / "summary.txt").read_text(encoding="utf-8")
    assert "処理時間: 分離 2.0秒 / 音程検出 2.0秒 / BPM 2.0秒 / 運指 2.0秒 / 合計 8.0秒" in summary


def test_tab_output_unchanged_by_timings(wav, tmp_path, pipeline):
    out = tmp_path / "o.txt"
    assert cli.main([str(wav), "-o", str(out)]) == 0
    assert "秒" not in out.read_text(encoding="utf-8")
