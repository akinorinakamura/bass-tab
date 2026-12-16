"""音域外の除外件数・オクターブ補正件数の集計と、CLI要約への表示。"""
import wave
from pathlib import Path

import pytest

from bass_tab import cli, separate
from bass_tab import transcribe as tr
from bass_tab.debug_output import format_summary
from bass_tab.models import Note
from bass_tab.tempo import Tempo
from bass_tab.transcribe import TranscribeStats, count_out_of_range

LOW_EVENTS = [(0.0, 0.5, 22, 0.9, None), (1.0, 1.5, 40, 0.9, None)]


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
def fake_basic_pitch(monkeypatch):
    def install(events):
        def stem(wav_path, work_dir, max_size_bytes=0):
            out = Path(work_dir) / "bass.wav"
            with wave.open(str(out), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(8000)
                w.writeframes(b"\x00\x00" * 800)
            return out

        monkeypatch.setattr(separate, "separate_bass", stem)
        monkeypatch.setattr(cli, "detect_tempo", lambda p, max_size_bytes=None: Tempo(100.0))
        monkeypatch.setattr(
            tr.importlib,
            "import_module",
            lambda name: type("M", (), {"predict": staticmethod(lambda p, **kw: (None, None, events))}),
        )

    return install


def _run(wav, tmp_path, capsys, *extra):
    out = tmp_path / "o.txt"
    assert cli.main([str(wav), "--engine", "basic-pitch", "-o", str(out), "--force", *extra]) == 0
    return out.read_text(encoding="utf-8"), capsys.readouterr()


def test_count_out_of_range():
    notes = [Note(0.0, 0.5, 22), Note(1.0, 0.5, 28), Note(2.0, 0.5, 67), Note(3.0, 0.5, 68)]
    assert count_out_of_range(notes, 28, 67) == 2
    assert count_out_of_range([], 28, 67) == 0


def test_stats_count_dropped_basic_pitch(wav, fake_basic_pitch):
    fake_basic_pitch(LOW_EVENTS)
    stats = TranscribeStats()
    tr.transcribe(wav, engine="basic-pitch", stats=stats)
    assert stats.out_of_range == 1
    assert stats.octave_folded == 0


def test_stats_count_folded_basic_pitch(wav, fake_basic_pitch):
    fake_basic_pitch(LOW_EVENTS)
    stats = TranscribeStats()
    tr.transcribe(wav, engine="basic-pitch", fold_octave=True, stats=stats)
    assert stats.octave_folded == 1
    assert stats.out_of_range == 0


def test_summary_line_on_stderr_only(wav, tmp_path, fake_basic_pitch, capsys):
    fake_basic_pitch(LOW_EVENTS)
    _, cap = _run(wav, tmp_path, capsys)
    assert "音域外で除外: 1件" in cap.err
    assert "音域外で除外" not in cap.out


def test_summary_shows_fold_count(wav, tmp_path, fake_basic_pitch, capsys):
    fake_basic_pitch(LOW_EVENTS)
    _, cap = _run(wav, tmp_path, capsys, "--fold-octave")
    assert "オクターブ補正: 1件" in cap.err
    assert "音域外で除外" not in cap.err


def test_summary_omits_line_when_zero(wav, tmp_path, fake_basic_pitch, capsys):
    fake_basic_pitch([(1.0, 1.5, 40, 0.9, None)])
    _, cap = _run(wav, tmp_path, capsys)
    assert "音域外で除外" not in cap.err
    assert "1件" not in cap.err


def test_quiet_hides_counts(wav, tmp_path, fake_basic_pitch, capsys):
    fake_basic_pitch(LOW_EVENTS)
    _, cap = _run(wav, tmp_path, capsys, "--quiet")
    assert "音域外で除外" not in cap.err


def test_tab_output_unchanged_by_stats(wav, tmp_path, fake_basic_pitch):
    fake_basic_pitch(LOW_EVENTS)
    with_stats = tr.transcribe(wav, engine="basic-pitch", stats=TranscribeStats())
    without = tr.transcribe(wav, engine="basic-pitch")
    assert with_stats == without


def test_format_summary_joins_counts():
    text = format_summary(
        note_count=1, unplayable_count=0, bpm=120.0, bpm_auto=False, out_of_range_count=3, octave_folded_count=5
    )
    assert text.splitlines()[-1] == "音域外で除外: 3件 / オクターブ補正: 5件"
    plain = format_summary(note_count=1, unplayable_count=0, bpm=120.0, bpm_auto=False)
    assert "件" not in plain
