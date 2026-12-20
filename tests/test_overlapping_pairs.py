import random
import time

from bass_tab.debug_output import count_overlapping_pairs
from bass_tab.models import Note


def _naive(notes):
    return sum(
        1
        for i, a in enumerate(notes)
        for b in notes[i + 1 :]
        if max(a.start, b.start) < min(a.start + a.duration, b.start + b.duration)
    )


def test_empty_and_single():
    assert count_overlapping_pairs([]) == 0
    assert count_overlapping_pairs([Note(0.0, 1.0, 40)]) == 0


def test_disjoint_and_touching():
    assert count_overlapping_pairs([Note(0.0, 1.0, 40), Note(2.0, 1.0, 41)]) == 0
    assert count_overlapping_pairs([Note(0.0, 1.0, 40), Note(1.0, 1.0, 41)]) == 0


def test_overlap():
    assert count_overlapping_pairs([Note(0.0, 2.0, 40), Note(1.0, 2.0, 41)]) == 1


def test_matches_naive_on_random_input():
    rng = random.Random(1)
    notes = [Note(rng.randint(0, 40) / 4, rng.randint(1, 12) / 4, 40) for _ in range(300)]
    assert count_overlapping_pairs(notes) == _naive(notes)


def test_all_overlapping_large_is_fast():
    n = 200_000
    notes = [Note(i * 1e-6, 1000.0, 40) for i in range(n)]
    t = time.perf_counter()
    assert count_overlapping_pairs(notes) == n * (n - 1) // 2
    assert time.perf_counter() - t < 5
