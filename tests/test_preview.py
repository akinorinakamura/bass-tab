import io
import wave

import numpy as np
import pytest

from bass_tab import cli, debug_output
from bass_tab.models import Note
from bass_tab.preview import SAMPLE_RATE, to_wav_bytes

NOTES = [Note(start=0.0, duration=0.5, midi=33), Note(start=0.5, duration=0.25, midi=40)]


def _read(data: bytes):
    with wave.open(io.BytesIO(data)) as w:
        frames = w.readframes(w.getnframes())
        return w.getnchannels(), w.getframerate(), np.frombuffer(frames, dtype="<i2")


def test_length_matches_end_time():
    channels, rate, pcm = _read(to_wav_bytes(NOTES))
    assert channels == 1
    assert abs(len(pcm) / rate - 0.75) <= 0.01


def test_peak_frequency_and_no_clipping():
    _, rate, pcm = _read(to_wav_bytes([Note(start=0.0, duration=1.0, midi=33)]))  # A1 = 55Hz
    assert np.max(np.abs(pcm)) < 32767
    spectrum = np.abs(np.fft.rfft(pcm.astype(float)))
    freqs = np.fft.rfftfreq(len(pcm), 1 / rate)
    assert abs(freqs[int(np.argmax(spectrum))] - 55.0) <= 1.0


def test_overlapping_notes_do_not_clip():
    notes = [Note(start=0.0, duration=1.0, midi=m) for m in (28, 33, 40, 45)]
    _, _, pcm = _read(to_wav_bytes(notes))
    assert np.max(np.abs(pcm)) <= 32767


def test_empty_notes_raise():
    with pytest.raises(ValueError):
        to_wav_bytes([])


@pytest.fixture
def notes_csv(tmp_path, monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("モデルは呼ばれないはず")

    monkeypatch.setattr(cli, "separated_bass", boom)
    monkeypatch.setattr(cli, "transcribe", boom)
    monkeypatch.setattr(cli, "detect_tempo", boom)
    p = tmp_path / "notes_clean.csv"
    debug_output.write_notes_clean(p, NOTES)
    return p


def test_cli_preview_with_from_notes(notes_csv, tmp_path):
    wav = tmp_path / "p.wav"
    out = tmp_path / "out.txt"
    assert cli.main(["--from-notes", str(notes_csv), "--bpm", "100", "-o", str(out), "--preview", str(wav), "-q"]) == 0
    _, rate, pcm = _read(wav.read_bytes())
    assert rate == SAMPLE_RATE
    assert abs(len(pcm) / rate - 0.75) <= 0.01


def test_cli_preview_no_overwrite_without_force(notes_csv, tmp_path):
    wav = tmp_path / "p.wav"
    wav.write_bytes(b"old")
    args = ["--from-notes", str(notes_csv), "--bpm", "100", "--preview", str(wav), "-q"]
    assert cli.main(args) == cli.EXIT_OUTPUT_DEST
    assert wav.read_bytes() == b"old"
    assert cli.main(args + ["--force"]) == 0
    assert wav.read_bytes() != b"old"


@pytest.mark.parametrize("to_file", [True, False])
@pytest.mark.parametrize(
    ("notes", "reason"),
    [
        ([], "ノートがありません"),
        ([Note(start=3600.0, duration=1.0, midi=33)], "長すぎます"),
    ],
)
def test_cli_preview_failure_still_outputs_tab(tmp_path, monkeypatch, capsys, notes, reason, to_file):
    monkeypatch.setattr(cli, "read_notes_csv", lambda p: notes)
    csv = tmp_path / "n.csv"
    csv.write_text("x")
    wav = tmp_path / "p.wav"
    out = tmp_path / "out.txt"
    args = ["--from-notes", str(csv), "--bpm", "100", "--preview", str(wav), "-q"]
    if to_file:
        args += ["-o", str(out)]
    assert cli.main(args) == cli.EXIT_PROCESSING_FAILED
    captured = capsys.readouterr()
    tab = out.read_text(encoding="utf-8") if to_file else captured.out
    assert "G|" in tab
    assert reason in captured.err
    assert "TAB譜は出力済みです" in captured.err
    assert not wav.exists()


def test_long_note_synthesis_is_capped():
    from bass_tab.preview import MAX_NOTE_SYNTH_SECONDS, synthesize_preview

    out = synthesize_preview([Note(start=0.0, duration=3000.0, midi=33)])
    assert len(out) == 3000 * SAMPLE_RATE  # 長さは終了時刻のまま
    cap = int(MAX_NOTE_SYNTH_SECONDS * SAMPLE_RATE)
    assert np.max(np.abs(out[cap + 10:])) == 0.0  # 打ち切り以降は無音


def test_short_note_unchanged_by_cap():
    from bass_tab.preview import synthesize_preview

    out = synthesize_preview([Note(start=0.0, duration=1.0, midi=33)])
    assert np.max(np.abs(out[-5:])) < 1e-3  # リリースで終端は0付近


def test_too_many_long_notes_rejected():
    from bass_tab.preview import synthesize_preview

    notes = [Note(start=0.0, duration=3000.0, midi=33)] * 10000
    with pytest.raises(ValueError, match="多すぎ"):
        synthesize_preview(notes)
