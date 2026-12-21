import pytest

from bass_tab import cli, debug_output
from bass_tab.export import count_leading_empty_bars, to_text_tab
from bass_tab.fingering import HardPassage
from bass_tab.models import Assignment, Note

# bpm=120, 4/4 → 1小節 2秒。最初のノートは 3 小節目（4.0秒）
LATE_NOTES = [Note(start=4.0, duration=0.5, midi=33), Note(start=6.0, duration=0.5, midi=40)]


@pytest.fixture
def forbidden(monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("--from-notes では呼ばれないはず")

    monkeypatch.setattr(cli, "separated_bass", boom)
    monkeypatch.setattr(cli, "transcribe", boom)
    monkeypatch.setattr(cli, "detect_tempo", boom)


def _csv(tmp_path, notes):
    p = tmp_path / "notes_clean.csv"
    debug_output.write_notes_clean(p, notes)
    return p


def _run(tmp_path, notes, *extra):
    out = tmp_path / "out.txt"
    args = ["--from-notes", str(_csv(tmp_path, notes)), "--bpm", "120", "-o", str(out), *extra]
    return cli.main(args), out


def _bar_count(text):
    numbers = [l for l in text.splitlines() if l and "|" not in l and not l.startswith("#")]
    return sum(len(l.split()) for l in numbers)


def test_count_leading_empty_bars():
    assert count_leading_empty_bars([4.0, 6.0], 120) == 2
    assert count_leading_empty_bars([0.5], 120) == 0
    assert count_leading_empty_bars([], 120) == 0


def test_trim_moves_first_note_to_bar_one(tmp_path, forbidden, capsys):
    code, out = _run(tmp_path, LATE_NOTES, "--trim")
    assert code == 0
    text = out.read_text(encoding="utf-8")
    plain_code, plain = _run(tmp_path, LATE_NOTES, "--force", "--no-collapse-rests")
    plain_text = plain.read_text(encoding="utf-8")
    assert _bar_count(plain_text) == 4
    assert _bar_count(text) == 2
    a_row = next(l for l in text.splitlines() if l.startswith("A|"))
    assert a_row.split("|")[1].startswith("0")  # 1小節目の頭に A 開放弦
    assert "# BPM: 120" in text  # BPMは変わらない
    assert "トリム: 先頭の空小節 2 小節を除きました" in capsys.readouterr().err


def test_without_trim_output_is_unchanged(tmp_path, forbidden):
    _, out = _run(tmp_path, LATE_NOTES)
    r = cli.assign_fingering(LATE_NOTES)
    expected = to_text_tab(
        r.assignments, r.unplayable, bpm=120.0, beats_per_bar=4, beat_unit=4, bpm_manual=True
    )
    assert out.read_text(encoding="utf-8") == expected


def test_trim_with_first_note_in_bar_one_changes_nothing(tmp_path, forbidden, capsys):
    notes = [Note(start=0.0, duration=0.5, midi=33)]
    _, trimmed = _run(tmp_path, notes, "--trim")
    t = trimmed.read_text(encoding="utf-8")
    _, plain = _run(tmp_path, notes, "--force")
    assert t == plain.read_text(encoding="utf-8")
    assert "空小節 0 小節" in capsys.readouterr().err


def test_trim_with_no_notes_keeps_empty_behavior(tmp_path, forbidden, capsys):
    code, out = _run(tmp_path, [], "--trim")
    assert code == 0
    err = capsys.readouterr().err
    assert cli.WARNING_NO_NOTES in err
    assert out.read_text(encoding="utf-8")


def test_to_text_tab_trim_bars_is_clamped():
    a = [Assignment(Note(4.0, 0.1, 33), 3, 0)]
    assert to_text_tab(a, bpm=120, trim_bars=99) == to_text_tab(a, bpm=120, trim_bars=2)


def test_hard_passage_bar_numbers_follow_trim():
    msg = cli.format_hard_passages(
        [HardPassage(start=4.0, kind="shift", amount=8)], 120, 0.0, 4, 4, trimmed_bars=2
    )
    assert "小節の目安: 1）" in msg


def test_cli_collapses_rests_by_default_and_can_disable(tmp_path, forbidden):
    _, out = _run(tmp_path, LATE_NOTES)
    assert "(2小節休み)" in out.read_text(encoding="utf-8")
    _, out = _run(tmp_path, LATE_NOTES, "--force", "--no-collapse-rests")
    text = out.read_text(encoding="utf-8")
    assert "小節休み" not in text
    assert _bar_count(text) == 4


def test_cli_midi_output_ignores_collapse_option(tmp_path, forbidden):
    args = ["--from-notes", str(_csv(tmp_path, LATE_NOTES)), "--bpm", "120"]
    a, b = tmp_path / "a.mid", tmp_path / "b.mid"
    assert cli.main([*args, "-o", str(a)]) == 0
    assert cli.main([*args, "-o", str(b), "--no-collapse-rests"]) == 0
    assert a.read_bytes() == b.read_bytes()
