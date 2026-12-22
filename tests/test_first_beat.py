import wave

import pytest

from bass_tab import cli, debug_output
from bass_tab.export import note_bar_numbers, quantize_note
from bass_tab.models import Note
from bass_tab.tempo import Tempo, apply_first_beat

# BPM120・4/4（1拍0.5秒、1小節2秒）で 2.5 秒を小節頭にする
NOTES = [Note(start=2.5, duration=0.5, midi=33), Note(start=4.5, duration=0.5, midi=35)]
PICKUP = Note(start=2.0, duration=0.5, midi=28)  # 小節頭の1拍前


def _csv(tmp_path, notes):
    path = tmp_path / "notes.csv"
    debug_output.write_notes_clean(path, notes)
    return str(path)


def _run(tmp_path, args, name="out.txt"):
    out = tmp_path / name
    assert cli.main([*args, "-o", str(out), "-q"]) == 0
    return out


def _bars(path):
    """TAB本文（--width 40 で1行に1小節）を、小節ごとの {弦名: 中身} にする。"""
    bars: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line[1:2] == "|":
            if line[0] == "G":
                bars.append({})
            bars[-1][line[0]] = line[2:-1]
    return bars


def test_first_note_is_at_bar_head(tmp_path):
    csv = _csv(tmp_path, NOTES)
    bars = _bars(_run(tmp_path, ["--from-notes", csv, "--bpm", "120", "--first-beat", "2.5", "--width", "40"]))
    assert len(bars) == 2
    assert bars[0]["A"].startswith("0")
    assert bars[1]["A"].startswith("2")


def test_notes_before_first_beat_are_kept_in_previous_bar(tmp_path):
    csv = _csv(tmp_path, [PICKUP, *NOTES])
    bars = _bars(_run(tmp_path, ["--from-notes", csv, "--bpm", "120", "--first-beat", "2.5", "--width", "40"]))
    assert len(bars) == 3
    assert bars[0]["E"].index("0") == 12 * 2  # 4拍目（16列中の13列目、1列は2文字）
    assert bars[1]["A"].startswith("0")


def test_midi_uses_same_bar_origin(tmp_path):
    args = ["--from-notes", _csv(tmp_path, NOTES), "--bpm", "120", "--first-beat", "2.5"]
    data = _run(tmp_path, args, "out.mid").read_bytes()
    assert b"\x00\x90\x21" in data  # 最初の音が tick 0


def test_apply_first_beat():
    beats = [0.3, 0.8, 1.3, 1.8]
    assert apply_first_beat(1.2, beats) == (1.3, 2)
    assert apply_first_beat(0.0, beats) == (0.3, 0)
    assert apply_first_beat(2.5, []) == (2.5, 0)


def test_beat_origin_keeps_interpolation():
    beats = [0.0, 0.5, 1.1, 1.8, 2.6]  # 間隔が伸びていく
    assert quantize_note(1.1, 0.0, 120.0, beat_times=beats, beat_origin=2)[0] == 0
    assert quantize_note(2.2, 0.0, 120.0, beat_times=beats, beat_origin=2)[0] == 6
    assert quantize_note(0.5, 0.0, 120.0, beat_times=beats, beat_origin=2)[0] == -4
    assert note_bar_numbers([0.5, 1.1], 120.0, beat_times=beats, beat_origin=2) == [1, 2]


def test_auto_bpm_uses_nearest_detected_beat(tmp_path, monkeypatch):
    wav = tmp_path / "in.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x10" * 8000)
    # 途中からテンポが遅くなるビート列（BPM120の一定テンポとは一致しない）
    beats = (0.5, 1.0, 1.5, 2.1, 2.7, 3.3, 3.9, 4.5)
    notes = [Note(start=1.5, duration=0.3, midi=33), Note(start=3.9, duration=0.3, midi=35)]
    monkeypatch.setattr(cli, "detect_tempo", lambda p, max_size_bytes=None: Tempo(120.0, beats[0], beats))
    monkeypatch.setattr(cli, "transcribe", lambda p, **kw: notes)
    monkeypatch.setattr(cli, "find_silent_regions", lambda *a: [])
    origins = []
    real = cli.format_hard_passages
    monkeypatch.setattr(cli, "format_hard_passages", lambda *a: origins.append(a[-1]) or real(*a))

    bars = _bars(_run(tmp_path, [str(wav), "--no-separate", "--first-beat", "1.6", "--width", "40"]))
    assert len(bars) == 2
    assert bars[0]["A"].startswith("0")
    assert bars[1]["A"].startswith("2")  # 補間により 3.9 秒は4拍後 = 次の小節の頭
    assert origins == [2]  # 警告の小節番号も同じビートを基準にする


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "-inf", "1e300", "abc"])
def test_invalid_first_beat_exits_2(value):
    with pytest.raises(SystemExit) as e:
        cli.main(["a.wav", f"--first-beat={value}"])
    assert e.value.code == cli.EXIT_USAGE
