"""実曲に近いフレーズでの運指の性質テスト（具体的な弦・フレットは固定しない）。"""

import time

import pytest

from bass_tab.fingering import assign_fingering, playability_stats
from bass_tab.models import Note
from tests.fixtures.phrases import FINGERING_PHRASES, POSITION_PHRASES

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


@pytest.mark.parametrize("name", sorted(POSITION_PHRASES))
def test_position_phrase_stays_under_one_hand_position(name):
    notes = POSITION_PHRASES[name]()
    r = assign_fingering(notes)
    assert r.unplayable == []
    assert [a.note.midi for a in r.assignments] == [n.midi for n in notes]
    frets = [a.fret for a in r.assignments if a.fret > 0]
    assert max(frets) <= 8
    assert max(frets) - min(frets) <= 4  # 連続する5フレット以内
    assert len({a.string for a in r.assignments}) >= 2


def test_open_string_is_preferred_over_high_fret_at_start():
    # 曲頭で手の位置が決まっていなくても、高いフレットへ逃げない
    r = assign_fingering([Note(0.0, 0.4, 28), Note(0.5, 0.4, 43)])
    assert [(a.string, a.fret) for a in r.assignments] == [(4, 0), (1, 0)]


def test_open_string_keeps_hand_position():
    # 開放弦をはさんでも手の位置は変わらない
    midis = [39, 41, 28, 44, 46]
    r = assign_fingering([Note(i * 0.5, 0.4, m) for i, m in enumerate(midis)])
    frets = [a.fret for a in r.assignments if a.fret > 0]
    assert r.assignments[2].fret == 0
    assert max(frets) - min(frets) <= 3


def test_open_string_cost_constant_discourages_open_strings(monkeypatch):
    from bass_tab import fingering

    monkeypatch.setattr(fingering, "OPEN_STRING_COST", 100)
    r = fingering.assign_fingering([Note(0.0, 0.4, 33)])
    assert [(a.string, a.fret) for a in r.assignments] == [(4, 5)]


def test_2000_single_notes_finish_quickly():
    pattern = [37, 39, 41, 42, 44, 46, 48, 49]
    notes = [Note(i * 0.25, 0.2, pattern[i % 8]) for i in range(2000)]
    t0 = time.perf_counter()
    r = assign_fingering(notes)
    assert time.perf_counter() - t0 < 3.0
    assert len(r.assignments) == 2000
