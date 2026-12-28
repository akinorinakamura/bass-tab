import time

import pytest

from bass_tab.fingering import MAX_CHORD_SPAN, Note, assign_fingering


def n(midi, start=0.0, dur=0.5):
    return Note(start, dur, midi)


def test_e1_is_open_fourth_string():
    r = assign_fingering([n(28)])
    assert [(a.string, a.fret) for a in r.assignments] == [(4, 0)]
    assert r.unplayable == []


def test_prefers_small_movement():
    # D3(50) は 1弦7F が最小。続く A2(45) は 1弦2F(移動5) より 2弦7F(移動0) を選ぶ
    r = assign_fingering([n(50, 0.0), n(45, 1.0)])
    assert [(a.string, a.fret) for a in r.assignments] == [(1, 7), (2, 7)]


def test_unplayable_does_not_raise():
    r = assign_fingering([n(27), n(28, 1.0), n(43 + 25, 2.0)])
    assert [a.note.midi for a in r.assignments] == [28]
    assert sorted(x.midi for x in r.unplayable) == [27, 68]


def test_chord_uses_different_strings():
    r = assign_fingering([n(28), n(35)])
    assert len({a.string for a in r.assignments}) == 2
    assert r.unplayable == []


def test_same_pitch_chord_second_goes_to_other_string():
    r = assign_fingering([n(43), n(43)])
    assert len({a.string for a in r.assignments}) == 2


def test_five_string_tuning():
    tuning = (23, 28, 33, 38, 43)
    r = assign_fingering([n(23)], tuning=tuning)
    assert [(a.string, a.fret) for a in r.assignments] == [(5, 0)]


def test_max_fret_argument():
    r = assign_fingering([n(28 + 13)], tuning=(28,), max_fret=12)
    assert len(r.unplayable) == 1


def test_empty():
    r = assign_fingering([])
    assert r.assignments == [] and r.unplayable == []


def test_more_notes_than_strings_overflow_to_unplayable():
    r = assign_fingering([n(m) for m in (28, 33, 38, 43, 45)])
    assert len(r.assignments) == 4
    assert len(r.unplayable) == 1
    assert len({a.string for a in r.assignments}) == 4


def test_large_group_finishes_quickly():
    notes = [n(m) for m in range(28, 40)]
    t0 = time.time()
    r = assign_fingering(notes)
    assert time.time() - t0 < 2
    assert len(r.assignments) + len(r.unplayable) == 12
    assert len({a.string for a in r.assignments}) == len(r.assignments)


def test_thirty_note_group_is_fast_and_overflow_is_unplayable():
    notes = [n(28 + i, dur=0.5 + i * 0.01) for i in range(30)]
    t0 = time.time()
    r = assign_fingering(notes)
    assert time.time() - t0 < 1
    assert len(r.assignments) + len(r.unplayable) == 30
    assert len({a.string for a in r.assignments}) == len(r.assignments)
    assert len(r.unplayable) >= 22  # 上限8音を超えた分は必ず unplayable


def test_chord_span_limit_respected():
    r = assign_fingering([n(33 + 7), n(38 + 12), n(43 + 1)])
    fretted = [a.fret for a in r.assignments if a.fret > 0]
    assert not fretted or max(fretted) - min(fretted) <= MAX_CHORD_SPAN
    assert len(r.assignments) + len(r.unplayable) == 3


def test_chord_tolerance_boundary():
    same = assign_fingering([n(43, 0.0), n(43, 0.02)])
    assert len({a.string for a in same.assignments}) == 2  # 同時扱い
    apart = assign_fingering([n(43, 0.0), n(43, 0.05)])
    assert apart.assignments[0].string == apart.assignments[1].string  # 別グループ


def test_prev_fret_carried_after_chord():
    r = assign_fingering([n(40, 0.0), n(47, 0.0), n(50, 1.0)])
    last = r.assignments[-1]
    assert last.note.midi == 50 and (last.string, last.fret) == (1, 7)


def test_unplayable_sorted_by_start():
    r = assign_fingering([n(10, 2.0), n(20, 0.0), n(28, 1.0)])
    assert [x.start for x in r.unplayable] == [0.0, 2.0]


def test_duplicate_same_object_ok():
    note = n(43)
    r = assign_fingering([note, note])
    assert len(r.assignments) == 2


def test_invalid_args():
    with pytest.raises(ValueError):
        assign_fingering([], tuning=(43, 28))
    with pytest.raises(ValueError):
        assign_fingering([], max_fret=-1)


# --- fold_to_range ---
from bass_tab.fingering import fold_to_range  # noqa: E402


def test_fold_low_note_up_and_assignable():
    folded = fold_to_range([n(22)])
    assert folded[0].midi == 34
    assert assign_fingering(folded).unplayable == []


def test_fold_boundaries_lowest_and_one_below():
    assert [x.midi for x in fold_to_range([n(28), n(27)])] == [28, 39]


def test_fold_high_note_down():
    # 標準4弦の最高音は G2(43)+24 = 67
    assert [x.midi for x in fold_to_range([n(67), n(68), n(80)])] == [67, 56, 56]


def test_fold_keeps_in_range_and_timing():
    note = Note(1.5, 0.25, 22)
    out = fold_to_range([n(40), note])
    assert out[0] == n(40)
    assert (out[1].start, out[1].duration) == (1.5, 0.25)


def test_fold_uses_tuning_lowest():
    five = (23, 28, 33, 38, 43)
    assert [x.midi for x in fold_to_range([n(23), n(22), n(11)], tuning=five)] == [23, 34, 23]
    assert fold_to_range([]) == []


def test_fold_empty_tuning_raises():
    with pytest.raises(ValueError):
        fold_to_range([n(22)], tuning=())


# --- 長尺の単音入力の計算量 ---


def _melody(count):
    """単音のベースライン（E1〜付近を行き来する合成列）。"""
    pattern = [28, 33, 38, 43, 40, 35, 30, 45]
    return [n(pattern[i % len(pattern)], start=i * 0.25, dur=0.2) for i in range(count)]


def test_5000_single_notes_finish_quickly():
    notes = _melody(5000)
    t0 = time.perf_counter()
    r = assign_fingering(notes)
    assert time.perf_counter() - t0 < 5.0
    assert len(r.assignments) == 5000
    assert r.unplayable == []


def test_work_scales_linearly_with_note_count(monkeypatch):
    from bass_tab import fingering

    def steps(count):
        calls = 0
        orig_cost = fingering._cost
        orig_cands = fingering._candidates

        def cost(*a, **k):
            nonlocal calls
            calls += 1
            return orig_cost(*a, **k)

        def cands(*a, **k):
            nonlocal calls
            calls += 1
            return orig_cands(*a, **k)

        monkeypatch.setattr(fingering, "_cost", cost)
        monkeypatch.setattr(fingering, "_candidates", cands)
        assign_fingering(_melody(count))
        monkeypatch.setattr(fingering, "_cost", orig_cost)
        monkeypatch.setattr(fingering, "_candidates", orig_cands)
        return calls

    small, large = steps(1000), steps(2000)
    assert small > 0
    assert large <= small * 2 + 10


def test_long_input_result_is_deterministic_regression():
    # 候補の近い音が続いても、手を動かさずに弾ける弦が選ばれ続ける（結果を固定）
    r = assign_fingering([n(45, 0.0), n(50, 1.0), n(45, 2.0), n(50, 3.0)])
    assert [(a.string, a.fret) for a in r.assignments] == [(2, 7), (1, 7), (2, 7), (1, 7)]
    assert assign_fingering(_melody(300)) == assign_fingering(_melody(300))


# --- 動的計画法（曲全体の移動量）---------------------------------------------


def _greedy_frets(midis):
    """旧実装と同じ貪欲法（比較用の基準）。単音のみ。"""
    from bass_tab.fingering import _candidates
    from bass_tab.models import DEFAULT_MAX_FRET, STANDARD_TUNING

    prev = None
    out = []
    for m in midis:
        c = _candidates(m, STANDARD_TUNING, DEFAULT_MAX_FRET)
        s, f = min(c, key=lambda sf: (abs(sf[1] - (prev or 0)) if sf[1] > 0 else 0, sf[1]))
        out.append((s, f))
        if f > 0:
            prev = f
    return out


def _movement(frets):
    f = [x for x in frets if x > 0]
    return sum(abs(a - b) for a, b in zip(f, f[1:]))


def _path_cost(path):
    """単音の (弦index, フレット) 列のコスト。手の位置は最も安くなるように選ぶ。"""
    from bass_tab import fingering as f

    best = {None: 0}  # 手の位置 → 累積コスト
    prev_string = None
    for string, fret in path:
        own = f.FRET_HEIGHT_COST * fret + f.OPEN_STRING_COST * (fret == 0)
        if prev_string is not None:
            own += f.STRING_CHANGE_COST * abs(string - prev_string)
        prev_string = string
        if fret == 0:
            best = {hand: cost + own for hand, cost in best.items()}
            continue
        best = {
            hand: own
            + min(
                cost + (0 if prev is None else f.SHIFT_COST * abs(hand - prev))
                for prev, cost in best.items()
            )
            for hand in range(max(1, fret - f.HAND_SPAN + 1), fret + 1)
        }
    return min(best.values())


def _dp_path(midis):
    # _path_cost は休みを考慮しないので、休み（1秒以上）ができない短い間隔で並べる
    r = assign_fingering([n(m, i * 0.1, 0.1) for i, m in enumerate(midis)])
    return [(4 - a.string, a.fret) for a in r.assignments]


def test_dp_never_worse_than_greedy_and_sometimes_better():
    import random

    rng = random.Random(1)
    strictly_better = 0
    for _ in range(300):
        midis = [rng.randint(33, 55) for _ in range(rng.randint(3, 8))]
        greedy = _path_cost(_greedy_frets(midis))
        dp = _path_cost(_dp_path(midis))
        assert dp <= greedy, midis
        strictly_better += dp < greedy
    assert strictly_better > 0


def test_dp_total_movement_not_worse_on_sample_phrase():
    from bass_tab.fingering import playability_stats

    midis = [28, 33, 38, 43, 40, 35, 30, 45, 50, 45, 52, 47, 40, 35]
    r = assign_fingering([n(m, i * 0.5) for i, m in enumerate(midis)])
    greedy = _movement([f for _, f in _greedy_frets(midis)])
    assert playability_stats(r.assignments).total_movement <= greedy


def test_1000_notes_with_chords_finish_quickly():
    notes = _melody(1000) + [n(35, i * 0.25) for i in range(0, 1000, 10)]
    t0 = time.perf_counter()
    r = assign_fingering(notes)
    assert time.perf_counter() - t0 < 3.0
    assert len(r.assignments) + len(r.unplayable) == len(notes)


def _span_of(assignments):
    frets = [a.fret for a in assignments if a.fret > 0]
    return max(frets) - min(frets) if frets else 0


def _min_possible_span(midis, tuning=(28, 33, 38, 43)):
    """総当たりで、全音を別々の弦で押さえたときの最小フレット幅。なければ None。"""
    import itertools

    best = None
    for strings in itertools.permutations(range(len(tuning)), len(midis)):
        frets = [m - tuning[s] for m, s in zip(midis, strings)]
        if any(not 0 <= f <= 24 for f in frets):
            continue
        fretted = [f for f in frets if f > 0]
        span = max(fretted) - min(fretted) if fretted else 0
        best = span if best is None else min(best, span)
    return best


def test_max_span_none_matches_default():
    notes = [n(40, 0.0), n(47, 0.0), n(45, 1.0), n(52, 1.0)]
    assert assign_fingering(notes, max_span=None) == assign_fingering(notes)


def test_max_span_picks_narrow_fingering_when_one_exists():
    import itertools

    for a, b in itertools.combinations(range(28, 60), 2):
        narrowest = _min_possible_span([a, b])
        if narrowest is None or narrowest > 3:
            continue
        result = assign_fingering([n(a), n(b)], max_span=3)
        assert not result.unplayable
        assert _span_of(result.assignments) <= 3, (a, b)


def test_max_span_too_small_falls_back_without_error():
    # 幅が1に収まらない和音でも、例外にならず最小コストの運指を返す
    notes = [n(40), n(46)]
    expected = assign_fingering(notes)
    result = assign_fingering(notes, max_span=1)
    narrowest = _min_possible_span([40, 46])
    if narrowest is not None and narrowest <= 1:
        assert _span_of(result.assignments) <= 1
    else:
        assert result == expected


def test_max_span_rejects_invalid_value():
    with pytest.raises(ValueError):
        assign_fingering([n(40)], max_span=0)


# --- 休みの後の運指 ---


def _low_note_after_high(low_start, high_dur=0.5, between=()):
    """MIDI 62 の後に MIDI 36 を鳴らしたときの、MIDI 36 の (弦, フレット)。"""
    r = assign_fingering([n(62, 0.0, high_dur), *between, n(36, low_start)])
    low = r.assignments[-1]
    assert low.note.midi == 36
    return (low.string, low.fret)


@pytest.mark.parametrize(
    ("low_start", "expected"),
    [
        (0.5, (4, 8)),  # 休みなし: 手の位置に近い E 弦
        (1.49, (4, 8)),  # 休みが 1.0 秒未満
        (1.5, (3, 3)),  # 休みがちょうど 1.0 秒: 低い位置の A 弦
    ],
)
def test_rest_ignores_hand_shift(low_start, expected):
    assert _low_note_after_high(low_start) == expected


@pytest.mark.parametrize(("low_start", "expected"), [(1.4, (4, 8)), (1.5, (3, 3))])
def test_open_note_does_not_affect_rest(low_start, expected):
    # 間の開放弦（A1）は、休みの判定に影響しない
    assert _low_note_after_high(low_start, between=[n(33, 0.8)]) == expected


def test_rest_is_measured_from_end_of_last_fretted_note():
    # 開始の差は1.5秒でも、押弦音が伸びていれば休みではない
    assert _low_note_after_high(1.5, high_dur=1.0) == (4, 8)
