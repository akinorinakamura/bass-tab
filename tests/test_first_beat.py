import wave

import pytest

from bass_tab import cli, debug_output
from bass_tab.export import note_bar_numbers, quantize_note
from bass_tab.models import Note
from bass_tab.tempo import Tempo, apply_first_beat, estimate_downbeat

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


# 0.5秒間隔の検出拍（BPM120）
BEATS = tuple(0.5 + 0.5 * i for i in range(24))


def _accented(period, phase):
    """phase 番目の拍から period 拍ごとに長く低い音、他の拍は短めの高い音。"""
    return [
        Note(start=t, duration=0.9, midi=33) if i % period == phase else Note(start=t, duration=0.4, midi=40)
        for i, t in enumerate(BEATS)
    ]


def _even(beats):
    return [Note(start=t, duration=0.5, midi=33) for t in beats]


@pytest.mark.parametrize("period", [4, 3])
def test_estimate_downbeat_finds_accented_phase(period):
    assert estimate_downbeat(_accented(period, 2), BEATS, period) == 2


def _riff(bar_beats, pattern):
    """同じ音高で、1小節の型 (小節内の開始位置[拍], 長さ[拍]) を繰り返す。"""
    return [
        Note(start=BEATS[0] + 0.5 * (bar + onset), duration=0.5 * length, midi=33)
        for bar in range(0, len(BEATS), bar_beats)
        for onset, length in pattern
    ]


@pytest.mark.parametrize(
    "bar_beats, pattern",
    [
        (4, [(0, 1), (1, 1), (2, 2)]),  # 4分・4分・2分
        (4, [(0, 1.5), (1.5, 0.5), (2, 2)]),  # 付点4分・8分・2分
        (3, [(0, 1), (1, 2)]),  # 4分・2分
    ],
)
def test_estimate_downbeat_ignores_length_only_difference(bar_beats, pattern):
    assert estimate_downbeat(_riff(bar_beats, pattern), BEATS, bar_beats) == 0


def test_estimate_downbeat_needs_first_phase_notes_to_compare_pitch():
    only_accents = [n for n in _accented(4, 2) if n.midi == 33]
    assert estimate_downbeat(only_accents, BEATS, 4) == 0


@pytest.mark.parametrize("part", [slice(None), slice(0, 10), slice(1, 10), slice(3, 22)])
def test_estimate_downbeat_keeps_first_beat_for_even_notes(part):
    assert estimate_downbeat(_even(BEATS[part]), BEATS, 4) == 0


def test_estimate_downbeat_keeps_first_beat_without_evidence():
    assert estimate_downbeat([], BEATS, 4) == 0
    assert estimate_downbeat(_accented(4, 2), (), 4) == 0
    assert estimate_downbeat([Note(start=BEATS[2], duration=1.0, midi=28)], BEATS, 4) == 0
    off_beat = [Note(start=n.start + 0.25, duration=n.duration, midi=n.midi) for n in _accented(4, 2)]
    assert estimate_downbeat(off_beat, BEATS, 4) == 0


def _fake_audio(tmp_path, monkeypatch, notes):
    wav = tmp_path / "in.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x10" * 8000)
    monkeypatch.setattr(cli, "detect_tempo", lambda p, max_size_bytes=None: Tempo(120.0, BEATS[0], BEATS))
    monkeypatch.setattr(cli, "transcribe", lambda p, **kw: notes)
    monkeypatch.setattr(cli, "find_silent_regions", lambda *a: [])
    return str(wav)


def test_estimated_downbeat_keeps_earlier_notes_and_reproduces(tmp_path, monkeypatch, capsys):
    wav = _fake_audio(tmp_path, monkeypatch, _accented(4, 2))
    debug = tmp_path / "dbg"
    out = _run(tmp_path, [wav, "--no-separate", "--width", "40", "--debug-dir", str(debug)])
    assert "--first-beat" in capsys.readouterr().err
    bars = _bars(out)
    assert len(bars) == 7  # 頭より前の2拍を入れる小節 + 6小節
    assert bars[0]["D"].count("2") == 2  # 頭より前の2音（MIDI 40）
    assert bars[1]["A"].startswith("0")  # 長く低い音が小節の頭
    again = _run(tmp_path, ["--from-notes", str(debug / "notes_clean.json"), "--width", "40"], "again.txt")
    assert _bars(again) == bars


@pytest.mark.parametrize("extra", [["--first-beat", "0.5"], ["--bpm", "120"], ["--time-signature", "6/8"]])
def test_downbeat_is_not_estimated(tmp_path, monkeypatch, extra):
    wav = _fake_audio(tmp_path, monkeypatch, _accented(4, 2))
    monkeypatch.setattr(cli, "estimate_downbeat", lambda *a: pytest.fail("推定してはいけない"))
    _run(tmp_path, [wav, "--no-separate", *extra])


def test_from_notes_does_not_estimate(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "estimate_downbeat", lambda *a: pytest.fail("推定してはいけない"))
    _run(tmp_path, ["--from-notes", _csv(tmp_path, _accented(4, 2)), "--bpm", "120"])
