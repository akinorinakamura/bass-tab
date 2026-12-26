"""ノート単位の信頼度（confidence）と --min-confidence のテスト。モデルはモック。"""
import wave
from pathlib import Path

import pytest

from bass_tab import cli
from bass_tab.debug_output import format_summary, read_notes_csv, write_notes_clean, write_notes_raw
from bass_tab.models import Note
from bass_tab.pyin_pitch import segment_notes
from bass_tab.tempo import Tempo
from bass_tab.transcribe import RawNote, drop_low_confidence


def test_segment_notes_confidence_is_mean_of_frames_clamped():
    midis = [40] * 10 + [None] * 3 + [43] * 10
    conf = [0.9] * 10 + [0.1] * 3 + [0.2] * 5 + [float("nan")] * 5
    kept, _ = segment_notes(midis, [], 0.01, min_duration=0.05, confidences=conf)
    assert kept[0].confidence == pytest.approx(0.9)
    assert kept[1].confidence == pytest.approx(0.1)  # nan は 0 として平均


def test_segment_notes_without_confidences_is_none():
    kept, _ = segment_notes([40] * 10, [], 0.01, min_duration=0.05)
    assert kept[0].confidence is None


def test_confidence_does_not_affect_note_equality():
    assert Note(0.0, 1.0, 40, 0.5) == Note(0.0, 1.0, 40)


def test_drop_low_confidence():
    notes = [Note(0, 1, 40, 0.9), Note(1, 1, 41, 0.2), Note(2, 1, 42, None), Note(3, 1, 43, 0.5)]
    kept, dropped = drop_low_confidence(notes, 0.5)
    assert [n.midi for n in kept] == [40, 42, 43]  # 境界は残す。None は残す
    assert dropped == 1
    assert drop_low_confidence(notes, 0.0) == (notes, 0)


def test_csv_roundtrip_and_old_csv_without_column(tmp_path):
    p = tmp_path / "n.csv"
    write_notes_clean(p, [Note(0.0, 0.5, 40, 0.8), Note(1.0, 0.5, 41)])
    assert p.read_text(encoding="utf-8").splitlines()[0].endswith(",confidence")
    notes = read_notes_csv(p)
    assert notes[0].confidence == pytest.approx(0.8) and notes[1].confidence is None
    old = tmp_path / "old.csv"
    old.write_text("start,end,midi,name,amplitude\n0.000,0.500,40,E2,\n", encoding="utf-8")
    assert read_notes_csv(old)[0].confidence is None


def test_raw_csv_has_confidence_column(tmp_path):
    p = tmp_path / "r.csv"
    write_notes_raw(p, [RawNote(0.0, 0.5, 40, 1.0, 0.75), RawNote(0.5, 1.0, 41, 0.3)])
    lines = p.read_text(encoding="utf-8").splitlines()
    assert lines[1].endswith(",0.750") and lines[2].endswith(",")


@pytest.mark.parametrize("bad", ["nan", "1.5", "-0.1", "abc"])
def test_csv_invalid_confidence_rejected(tmp_path, bad):
    from bass_tab.audio_input import InputValidationError

    p = tmp_path / "bad.csv"
    p.write_text(f"start,end,midi,confidence\n0,0.5,40,{bad}\n", encoding="utf-8")
    with pytest.raises(InputValidationError):
        read_notes_csv(p)


def test_summary_mentions_dropped_count():
    text = format_summary(note_count=1, unplayable_count=0, bpm=100, bpm_auto=False, low_confidence_count=3)
    assert "低信頼で除外: 3件" in text
    assert "低信頼" not in format_summary(note_count=1, unplayable_count=0, bpm=100, bpm_auto=False)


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
def fake(monkeypatch, tmp_path):
    def fake_separate(wav_path, work_dir, max_size_bytes=0):
        out = Path(work_dir) / "bass.wav"
        out.write_bytes(b"x")
        return out

    from bass_tab import separate

    monkeypatch.setattr(separate, "separate_bass", fake_separate)
    monkeypatch.setattr(
        cli,
        "transcribe",
        lambda p, **kw: [Note(0.0, 0.5, 33, 0.9), Note(1.0, 0.5, 38, 0.2)],
    )
    monkeypatch.setattr(cli, "detect_tempo", lambda p, max_size_bytes=None: Tempo(100.0, 0.0))
    monkeypatch.setattr(cli, "measure_rms", lambda p: (_ for _ in ()).throw(RuntimeError("skip")))


def test_min_confidence_removes_notes_from_tab_and_csv(wav, tmp_path, fake, capsys):
    d = tmp_path / "dbg"
    out = tmp_path / "o.txt"
    assert cli.main([str(wav), "--min-confidence", "0.5", "--debug-dir", str(d), "-o", str(out)]) == 0
    assert len((d / "notes_clean.csv").read_text(encoding="utf-8").splitlines()) == 2
    assert "低信頼で除外: 1件" in capsys.readouterr().err


def test_default_keeps_all_notes(wav, tmp_path, fake, capsys):
    d = tmp_path / "dbg"
    assert cli.main([str(wav), "--debug-dir", str(d), "-o", str(tmp_path / "o.txt")]) == 0
    assert len((d / "notes_clean.csv").read_text(encoding="utf-8").splitlines()) == 3
    assert "低信頼" not in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["-0.1", "1.5", "nan", "inf", "x"])
def test_min_confidence_out_of_range_exits_2(wav, bad, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main([str(wav), "--min-confidence", bad])
    assert e.value.code == 2


def test_from_notes_with_old_csv_and_filter(tmp_path, capsys):
    csv_path = tmp_path / "n.csv"
    csv_path.write_text(
        "start,end,midi,confidence\n0,0.5,33,0.9\n1,1.5,38,0.1\n2,2.5,40,\n", encoding="utf-8"
    )
    out = tmp_path / "o.txt"
    assert cli.main(["--from-notes", str(csv_path), "--bpm", "100", "--min-confidence", "0.5", "-o", str(out)]) == 0
    assert "低信頼で除外: 1件" in capsys.readouterr().err


def test_detect_notes_confidence_high_for_clear_and_low_for_noisy(monkeypatch):
    import sys
    import types

    import numpy as np

    from bass_tab.pyin_pitch import detect_notes

    lib = types.SimpleNamespace()
    lib.note_to_hz = lambda n: 30.0
    lib.hz_to_midi = lambda hz: 40.0
    prob = np.array([0.95] * 20 + [0.2] * 20)
    lib.pyin = lambda y, **kw: (np.full(40, 100.0), np.ones(40, dtype=bool), prob)
    rms = np.array([1.0] * 16 + [0.5] * 4 + [1.0] * 20)  # 20 で音量が上がる（弾き直し）
    lib.feature = types.SimpleNamespace(rms=lambda **kw: rms[None, :])
    lib.onset = types.SimpleNamespace(onset_detect=lambda **kw: np.array([20]))
    monkeypatch.setitem(sys.modules, "librosa", lib)
    kept, _ = detect_notes(np.zeros(100), 22050, min_duration=0.0)
    assert kept[0].confidence == pytest.approx(0.95)
    assert kept[1].confidence == pytest.approx(0.2)
    assert drop_low_confidence(kept, 0.5)[1] == 1
