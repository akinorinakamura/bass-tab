from bass_tab.models import Note
from bass_tab.quality import (
    compute_quality,
    format_quality_warning,
    polyphony_excess_rate,
    quality_reasons,
    removal_rate,
)


def line(n):
    return [Note(start=i * 0.5, duration=0.4, midi=40) for i in range(n)]


def test_removal_rate():
    assert removal_rate(1, 3) == 0.25
    assert removal_rate(0, 0) == 0.0


def test_polyphony_excess_rate():
    assert polyphony_excess_rate([]) == 0.0
    assert polyphony_excess_rate(line(10)) == 0.0
    chord = [Note(0.0, 1.0, 40 + i) for i in range(3)]
    assert polyphony_excess_rate(chord, 2) == 1.0
    assert polyphony_excess_rate(chord, 3) == 0.0


def test_metrics_values():
    m = compute_quality(line(30), out_of_range=10, low_confidence=30, too_short=0)
    assert m.out_of_range_rate == 0.25
    assert m.low_confidence_rate == 0.5
    assert m.too_short_rate == 0.0
    assert m.polyphony_excess_rate == 0.0


def test_normal_notes_no_warning():
    m = compute_quality(line(30), out_of_range=2, low_confidence=1, too_short=1)
    assert quality_reasons(m) == []
    assert format_quality_warning(m) is None


def test_each_threshold_warns():
    assert "音域外" in format_quality_warning(compute_quality(line(20), out_of_range=40))
    assert "低信頼" in format_quality_warning(compute_quality(line(20), low_confidence=40))
    assert "短い" in format_quality_warning(compute_quality(line(20), too_short=40))
    poly = [Note(i * 2.0, 1.0, 40 + k) for i in range(10) for k in range(3)]
    assert "同時" in format_quality_warning(compute_quality(poly))
    assert "検出品質が低い可能性" in format_quality_warning(compute_quality(line(20), out_of_range=40))


def test_too_few_notes_not_judged():
    assert format_quality_warning(compute_quality(line(2), out_of_range=5)) is None
    assert format_quality_warning(compute_quality([])) is None
