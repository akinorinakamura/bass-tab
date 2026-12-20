"""--min-note-ms（最小ノート長）のテスト。モデルはモック。"""
import wave
from pathlib import Path

import pytest

from bass_tab import cli
from bass_tab.debug_output import format_summary
from bass_tab.models import Note
from bass_tab.pyin_pitch import segment_notes
from bass_tab.tempo import Tempo
from bass_tab.transcribe import TranscribeStats, clean_notes


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "in.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(b"\x00\x00" * 2205)
    return p


@pytest.fixture
def fake(monkeypatch):
    seen = {}

    def fake_separate(wav_path, work_dir, max_size_bytes=0):
        out = Path(work_dir) / "bass.wav"
        out.write_bytes(b"x")
        return out

    def fake_transcribe(p, **kw):
        seen.update(kw)
        stats = kw.get("stats")
        min_d = kw.get("min_duration", 0.05)
        notes = [Note(0.0, 0.5, 33), Note(1.0, 0.08, 38), Note(2.0, 0.2, 40)]
        kept = [n for n in notes if n.duration >= min_d]
        if stats is not None:
            stats.too_short += len(notes) - len(kept)
        return kept

    from bass_tab import separate

    monkeypatch.setattr(separate, "separate_bass", fake_separate)
    monkeypatch.setattr(cli, "transcribe", fake_transcribe)
    monkeypatch.setattr(cli, "detect_tempo", lambda p, max_size_bytes=None: Tempo(100.0, 0.0))
    monkeypatch.setattr(cli, "measure_rms", lambda p: (_ for _ in ()).throw(RuntimeError("skip")))
    return seen


def test_segment_notes_larger_threshold_drops_short():
    midis = [40] * 5 + [None] * 2 + [43] * 20
    kept_small, _ = segment_notes(midis, [], 0.01, min_duration=0.05)
    kept_large, everything = segment_notes(midis, [], 0.01, min_duration=0.1)
    assert len(kept_small) == 2
    assert len(kept_large) == 1 and len(everything) == 2


def test_clean_notes_larger_threshold_drops_short():
    notes = [Note(0.0, 0.5, 33), Note(1.0, 0.08, 38)]
    assert len(clean_notes(notes, min_duration=0.05)) == 2
    assert len(clean_notes(notes, min_duration=0.1)) == 1


def test_default_passes_no_min_duration_and_no_too_short_in_summary(wav, fake, tmp_path, capsys):
    assert cli.main([str(wav), "-o", str(tmp_path / "o.txt")]) == 0
    assert "min_duration" not in fake
    assert "短すぎて除外" not in capsys.readouterr().err


def test_min_note_ms_reaches_transcribe_and_reports_count(wav, fake, tmp_path, capsys):
    assert cli.main([str(wav), "--min-note-ms", "100", "-o", str(tmp_path / "o.txt")]) == 0
    assert fake["min_duration"] == pytest.approx(0.1)
    assert "短すぎて除外: 1件" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["0", "-5", "nan", "inf", "x", "100000"])
def test_min_note_ms_invalid_exits_2_with_japanese_message(wav, bad, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main([str(wav), "--min-note-ms", bad])
    assert e.value.code == 2
    assert "指定してください" in capsys.readouterr().err


def test_summary_shows_too_short_only_when_nonzero():
    assert "短すぎて除外: 2件" in format_summary(note_count=1, unplayable_count=0, bpm=100, bpm_auto=False, too_short_count=2)
    assert "短すぎて除外" not in format_summary(note_count=1, unplayable_count=0, bpm=100, bpm_auto=False)


def test_transcribe_stats_default_zero():
    assert TranscribeStats().too_short == 0
