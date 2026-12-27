import pytest

from bass_tab.fingering import (
    PlayabilityStats,
    assign_fingering,
    playability_stats,
)
from bass_tab.models import Assignment, Note
from tests.fixtures.phrases import PHRASES


def a(midi, string, fret, start):
    return Assignment(Note(start, 0.4, midi), string, fret)


def test_empty_input_does_not_raise():
    assert playability_stats([]) == PlayabilityStats()


def test_single_note_has_no_movement():
    s = playability_stats([a(45, 3, 12, 0.0)])
    assert (s.total_movement, s.max_movement, s.position_shifts) == (0, 0, 0)


def test_far_string_choice_has_larger_movement():
    # 同じ音列 D3(50) → A2(45) を、近い弦と遠い弦で手組みして比べる
    far =[a(50, 1, 7, 0.0), a(45, 3, 12, 0.5)]  # 高い弦の7Fから低い弦の12Fへ
    near = [a(50, 1, 7, 0.0), a(45, 2, 7, 0.5)]  # 隣の弦で同じ位置
    assert (
        playability_stats(far).total_movement > playability_stats(near).total_movement
    )
    assert playability_stats(far).position_shifts == 0
    assert playability_stats(near).total_movement == 0


def test_position_shift_counted_over_threshold():
    s = playability_stats([a(0, 4, 1, 0.0), a(0, 4, 7, 0.5), a(0, 4, 12, 1.0)])
    assert s.total_movement == 11
    assert s.max_movement == 6
    assert s.position_shifts == 1  # 6 > 5、5 は数えない


def test_open_strings_ratio_and_ignored_in_movement():
    s = playability_stats([a(28, 4, 0, 0.0), a(30, 4, 2, 0.5), a(28, 4, 0, 1.0), a(32, 4, 4, 1.5)])
    assert s.open_ratio == 0.5
    assert s.total_movement == 2


def test_input_order_does_not_matter():
    xs = [a(50, 1, 7, 0.0), a(45, 3, 12, 0.5), a(40, 3, 7, 1.0)]
    assert playability_stats(xs) == playability_stats(list(reversed(xs)))


# 現在の貪欲法の指標に少し余裕を持たせた上限（悪化の検知が目的）
LIMITS = {
    "scale": dict(total=4, max=2, shifts=0),
    "root_notes": dict(total=4, max=3, shifts=0),
    "octave_jumps": dict(total=8, max=6, shifts=1),
    "high_register": dict(total=30, max=8, shifts=2),
}


@pytest.mark.parametrize("name", sorted(PHRASES))
def test_phrase_playability_within_limits(name):
    notes = PHRASES[name]()
    r = assign_fingering(notes)
    assert r.unplayable == []
    s = playability_stats(r.assignments)
    lim = LIMITS[name]
    assert s.total_movement <= lim["total"]
    assert s.max_movement <= lim["max"]
    assert s.position_shifts <= lim["shifts"]


# --- find_hard_passages ---
from bass_tab.fingering import HardPassage, find_hard_passages  # noqa: E402


def test_hard_passages_empty_and_single():
    assert find_hard_passages([]) == []
    assert find_hard_passages([a(40, 4, 5, 0.0)]) == []


def test_hard_passages_shift_boundary():
    at = [a(40, 4, 2, 0.0), a(45, 4, 7, 1.0)]  # 移動 5 = 閾値ちょうど
    assert find_hard_passages(at) == []
    over = [a(40, 4, 2, 0.0), a(46, 4, 8, 1.0)]  # 移動 6
    assert find_hard_passages(over) == [HardPassage(start=1.0, kind="shift", amount=6)]


def test_hard_passages_open_string_not_counted_as_shift():
    notes = [a(40, 4, 12, 0.0), a(33, 3, 0, 1.0), a(41, 4, 13, 2.0)]
    assert find_hard_passages(notes) == []


def test_hard_passages_chord_span_over_limit():
    ok = [a(40, 4, 1, 0.0), a(45, 3, 5, 0.0)]  # 幅 4 = 上限ちょうど
    assert find_hard_passages(ok) == []
    wide = [a(40, 4, 1, 0.0), a(46, 3, 7, 0.0)]  # 幅 6
    assert find_hard_passages(wide) == [HardPassage(start=0.0, kind="span", amount=6)]


def test_hard_passages_custom_thresholds():
    notes = [a(40, 4, 2, 0.0), a(45, 4, 7, 1.0)]
    assert len(find_hard_passages(notes, shift_threshold=4)) == 1


@pytest.mark.parametrize(
    "next_start, warned",
    [(1.3, True), (1.4, False), (5.0, False)],  # 前の音は 0.4 秒で終わる
)
def test_hard_passages_shift_ignored_after_rest(next_start, warned):
    notes = [a(40, 4, 2, 0.0), a(46, 4, 8, next_start)]
    expected = [HardPassage(start=next_start, kind="shift", amount=6)] if warned else []
    assert find_hard_passages(notes) == expected


def test_hard_passages_rest_counted_from_end_of_previous_note():
    long_note = Assignment(Note(0.0, 2.0, 40), 4, 2)
    notes = [long_note, a(46, 4, 8, 2.5)]  # 開始の差は 2.5 秒だが、空きは 0.5 秒
    assert [p.kind for p in find_hard_passages(notes)] == ["shift"]


def test_hard_passages_rest_uses_last_fretted_note():
    # 開放弦は押弦ではないので、空きは 2F の終了から数える
    notes = [a(40, 4, 2, 0.0), a(33, 3, 0, 1.0), a(46, 4, 8, 1.5)]
    assert find_hard_passages(notes) == []


def test_hard_passages_span_reported_after_rest():
    notes = [a(40, 4, 1, 0.0), a(46, 4, 8, 3.0), a(52, 3, 14, 3.0)]  # 幅 6
    assert find_hard_passages(notes) == [HardPassage(start=3.0, kind="span", amount=6)]


def test_smaller_max_span_never_increases_wide_passages():
    from bass_tab.fingering import assign_fingering
    from bass_tab.models import Note

    notes = []
    for i, (a, b) in enumerate([(40, 47), (43, 50), (45, 52), (47, 53), (41, 48)]):
        notes += [Note(i * 1.0, 0.5, a), Note(i * 1.0, 0.5, b)]

    def wide(max_span):
        result = assign_fingering(notes, max_span=max_span)
        return sum(1 for p in find_hard_passages(result.assignments, max_span=2) if p.kind == "span")

    counts = [wide(s) for s in (None, 4, 3, 2)]
    assert counts == sorted(counts, reverse=True)
