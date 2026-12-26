import wave

import pytest

from bass_tab import cli
from bass_tab.debug_output import format_summary
from bass_tab.models import Note
from bass_tab.octave_fix import fix_isolated_octave_jumps

E2, E3, A2 = 40, 52, 45


def seq(midis, dur=0.4, step=0.5):
    return [Note(start=i * step, duration=dur, midi=m) for i, m in enumerate(midis)]


def _wav(tmp_path):
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(b"\x00\x10" * 22050)
    return path


def _cli_midis(tmp_path, monkeypatch, args):
    """CLIを実行し、運指の割り当てに渡った音高の列を返す。"""
    seen = []
    original = cli.assign_fingering

    def spy(notes, *a, **k):
        seen.append([n.midi for n in notes])
        return original(notes, *a, **k)

    monkeypatch.setattr(cli, "assign_fingering", spy)
    assert cli.main([*args, "--bpm", "120", "-o", str(tmp_path / "out.txt"), "-q"]) == 0
    return seen[0]


@pytest.mark.parametrize("midis", [[33, 45, 33, 45, 33], [45, 33, 45, 33], [33, 45] * 4])
def test_alternating_octaves_untouched(midis):
    notes = seq(midis)
    assert fix_isolated_octave_jumps(notes) == (notes, 0)


def test_repeated_octave_pop_untouched():
    notes = seq([33, 33, 33, 45, 33, 33, 33, 45, 33])
    assert fix_isolated_octave_jumps(notes) == (notes, 0)


def test_same_pitch_in_another_phrase_does_not_block_fix():
    notes = seq([E3, E2, E2, E3, E2, E2])
    notes[0] = Note(start=-5.0, duration=0.4, midi=E3)
    fixed, n = fix_isolated_octave_jumps(notes)
    assert n == 1 and fixed[3].midi == E2


@pytest.mark.parametrize("extra, fixed_midi", [([], E2), (["--no-octave-fix"], E3)])
def test_cli_applies_fix_to_detected_notes_unless_disabled(tmp_path, monkeypatch, extra, fixed_midi):
    monkeypatch.setattr(cli, "_separate_and_transcribe", lambda *a, **k: (seq([E2, E2, E3, E2, E2]), 0))
    assert _cli_midis(tmp_path, monkeypatch, [str(_wav(tmp_path)), *extra])[2] == fixed_midi


def test_cli_from_notes_keeps_edited_octave_leap(tmp_path, monkeypatch):
    csv = tmp_path / "notes.csv"
    rows = "".join(f"{i * 0.5},{i * 0.5 + 0.4},{m}\n" for i, m in enumerate([E2, E2, E3, E2, E2]))
    csv.write_text("start,end,midi\n" + rows, encoding="utf-8")
    assert _cli_midis(tmp_path, monkeypatch, ["--from-notes", str(csv)]) == [E2, E2, E3, E2, E2]


def test_isolated_jump_is_fixed_and_only_pitch_changes():
    notes = seq([E2, E2, E3, E2, E2])
    fixed, n = fix_isolated_octave_jumps(notes)
    assert n == 1
    assert [x.midi for x in fixed] == [E2] * 5
    assert [(x.start, x.duration) for x in fixed] == [(x.start, x.duration) for x in notes]


def test_isolated_low_jump_is_fixed():
    fixed, n = fix_isolated_octave_jumps(seq([E3, E3, E2, E3]))
    assert n == 1 and [x.midi for x in fixed] == [E3] * 4


def test_real_octave_leap_untouched():
    notes = seq([E2, E2, E3, E3, E3])
    assert fix_isolated_octave_jumps(notes) == (notes, 0)


def test_two_consecutive_untouched():
    notes = seq([E2, E2, E3, E3, E2, E2])
    assert fix_isolated_octave_jumps(notes) == (notes, 0)


def test_fix_result_out_of_range_untouched():
    # 補正後の 68 は G2 の24フレット(67)を超える
    notes = seq([68, 68, 56, 68])
    assert fix_isolated_octave_jumps(notes) == (notes, 0)
    # 補正後の 27 は E1(28)より低い
    notes = seq([27, 27, 39, 27])
    assert fix_isolated_octave_jumps(notes) == (notes, 0)


def test_far_neighbors_or_large_gap_untouched():
    notes = seq([E2, E2, E3, A2, A2])
    assert fix_isolated_octave_jumps(notes)[1] == 0
    notes = seq([E2, E2, E3, E2, E2], step=2.0)
    assert fix_isolated_octave_jumps(notes)[1] == 0


def test_short_input_and_empty():
    assert fix_isolated_octave_jumps([]) == ([], 0)
    notes = seq([E2, E3])
    assert fix_isolated_octave_jumps(notes) == (notes, 0)


def test_summary_shows_count():
    text = format_summary(note_count=1, unplayable_count=0, bpm=100, bpm_auto=False, octave_jump_fixed_count=2)
    assert "孤立音のオクターブ補正: 2件" in text
    assert "孤立音" not in format_summary(note_count=1, unplayable_count=0, bpm=100, bpm_auto=False)
