from bass_tab.debug_output import format_summary
from bass_tab.models import Note
from bass_tab.octave_fix import fix_isolated_octave_jumps

E2, E3, A2 = 40, 52, 45


def seq(midis, dur=0.4, step=0.5):
    return [Note(start=i * step, duration=dur, midi=m) for i, m in enumerate(midis)]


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
