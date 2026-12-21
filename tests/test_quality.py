import pytest

from bass_tab import cli
from bass_tab.models import Note
from bass_tab.pyin_pitch import segment_notes
from bass_tab.quality import (
    compute_quality,
    drop_quiet_notes,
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


def voiced(*velocities):
    return [Note(i * 0.5, 0.4, 40, velocity=v) for i, v in enumerate(velocities)]


def test_drop_quiet_notes_below_median_ratio():
    # 中央値 0.8、閾値 0.4。ちょうど閾値の音は残る
    kept, dropped = drop_quiet_notes(voiced(0.8, 0.4, 0.39, 1.0, 0.9), 0.5)
    assert [n.velocity for n in kept] == [0.8, 0.4, 1.0, 0.9]
    assert dropped == 1


def test_drop_quiet_notes_keeps_unknown_velocity():
    notes = voiced(None, 1.0, 0.1, 1.0, None)
    kept, dropped = drop_quiet_notes(notes, 0.5)
    assert [n.velocity for n in kept] == [None, 1.0, 1.0, None]
    assert dropped == 1
    assert drop_quiet_notes(voiced(None, None), 0.5) == (voiced(None, None), 0)
    assert drop_quiet_notes([], 0.5) == ([], 0)


def test_segment_notes_velocity_is_frame_mean():
    kept, _ = segment_notes([40, 40, None, 43], [], 0.1, 0.0, velocities=[0.2, 0.4, 0.9, 0.5])
    assert [n.velocity for n in kept] == pytest.approx([0.3, 0.5])
    kept, _ = segment_notes([40], [], 0.1, 0.0)
    assert kept[0].velocity is None


def run_cli(monkeypatch, tmp_path, notes, *options):
    path = tmp_path / "notes.csv"
    path.write_text("start,end,midi\n0,1,40\n", encoding="utf-8")
    monkeypatch.setattr(cli, "read_notes_csv", lambda _: list(notes))  # CSVは音量を持たないので差し替える
    return cli.main(["--from-notes", str(path), "--bpm", "120", *options])


def test_cli_min_velocity_ratio(monkeypatch, tmp_path, capsys):
    notes = voiced(1.0, 0.1, 1.0)
    assert run_cli(monkeypatch, tmp_path, notes) == 0
    default = capsys.readouterr()
    assert "弱音で除外" not in default.err
    assert "整理後のノート数: 3" in default.err

    assert run_cli(monkeypatch, tmp_path, notes, "--min-velocity-ratio", "0.5") == 0
    filtered = capsys.readouterr()
    assert "弱音で除外: 1件" in filtered.err
    assert "整理後のノート数: 2" in filtered.err
    assert filtered.out != default.out


def test_cli_min_velocity_ratio_without_velocity(monkeypatch, tmp_path, capsys):
    notes = voiced(None, None)
    assert run_cli(monkeypatch, tmp_path, notes) == 0
    default = capsys.readouterr()
    assert run_cli(monkeypatch, tmp_path, notes, "--min-velocity-ratio", "0.5") == 0
    assert capsys.readouterr() == default


@pytest.mark.parametrize("value", ["-1", "0", "nan", "inf", "abc"])
def test_cli_min_velocity_ratio_invalid(value, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["x.wav", f"--min-velocity-ratio={value}"])
    assert e.value.code == cli.EXIT_USAGE
    assert "--min-velocity-ratio" in capsys.readouterr().err
