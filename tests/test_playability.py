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
