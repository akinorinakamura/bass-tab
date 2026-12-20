"""実曲に近いフレーズでの運指の性質テスト（具体的な弦・フレットは固定しない）。"""

import pytest

from bass_tab.fingering import assign_fingering, playability_stats
from tests.fixtures.phrases import FINGERING_PHRASES

# 連続する2音の押弦フレット移動の上限（開放弦をまたぐ場合は除く）
MAX_STEP = 7


def _ordered(name):
    r = assign_fingering(FINGERING_PHRASES[name]())
    assert r.unplayable == []
    return sorted(r.assignments, key=lambda x: x.note.start)


@pytest.mark.parametrize("name", sorted(FINGERING_PHRASES))
def test_all_notes_assigned_with_right_pitch(name):
    notes = FINGERING_PHRASES[name]()
    out = _ordered(name)
    assert [a.note.midi for a in out] == [n.midi for n in notes]


@pytest.mark.parametrize("name", sorted(FINGERING_PHRASES))
def test_consecutive_fret_movement_is_bounded(name):
    out = _ordered(name)
    for prev, cur in zip(out, out[1:]):
        if prev.fret == 0 or cur.fret == 0:
            continue
        assert abs(cur.fret - prev.fret) <= MAX_STEP, (prev, cur)
    assert playability_stats(out).max_movement <= MAX_STEP


@pytest.mark.parametrize("name", sorted(FINGERING_PHRASES))
def test_fret_range_is_bounded(name):
    out = _ordered(name)
    frets = [a.fret for a in out if a.fret > 0]
    assert max(frets, default=0) <= 24
    assert max(frets, default=0) - min(frets, default=0) <= 12


@pytest.mark.parametrize("name", sorted(FINGERING_PHRASES))
def test_repeated_pitch_uses_same_string_and_fret(name):
    out = _ordered(name)
    for prev, cur in zip(out, out[1:]):
        if prev.note.midi == cur.note.midi:
            assert (prev.string, prev.fret) == (cur.string, cur.fret)


def test_repeated_root_stays_in_one_position():
    out = _ordered("repeated_root")
    assert len({(a.string, a.fret) for a in out[:8]}) == 1


@pytest.mark.parametrize("name", ["octave_shuttle", "fifth_leaps", "octave_jumps"])
def test_leaps_use_different_strings_without_big_shift(name):
    out = _ordered(name)
    for prev, cur in zip(out, out[1:]):
        if abs(cur.note.midi - prev.note.midi) >= 7 and 0 not in (prev.fret, cur.fret):
            assert cur.string != prev.string
            assert abs(cur.fret - prev.fret) <= 5
