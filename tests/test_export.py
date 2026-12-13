from bass_tab.export import TabNote, to_text_tab

# bpm=120 → 16分音符 = 0.125秒、1小節(4/4) = 16列


def rows(text):
    return [l for l in text.splitlines() if l and not l.startswith("#")]


def test_four_rows_high_to_low():
    r = rows(to_text_tab([TabNote(0.0, 28, 0, 0)]))
    assert [l[0] for l in r] == ["G", "D", "A", "E"]
    assert r[3].startswith("E|0")


def test_two_digit_alignment():
    notes = [TabNote(0.0, 40, 0, 12), TabNote(0.125, 45, 1, 5)]
    r = rows(to_text_tab(notes))
    assert r[3].startswith("E|12-")
    assert r[2].startswith("A|---5")
    assert len({len(l) for l in r}) == 1


def test_bar_line_position():
    notes = [TabNote(0.0, 28, 0, 0), TabNote(2.0, 28, 0, 3)]  # 2.0秒 = 小節2の頭
    r = rows(to_text_tab(notes, bpm=120, max_width=1000))
    cell = 2
    bars = r[3][2:].split("|")
    assert len(bars[0]) == 16 * cell
    assert bars[1].startswith("3")


def test_wrap_at_bar_boundary():
    notes = [TabNote(i * 2.0, 28, 0, 1) for i in range(4)]
    r = rows(to_text_tab(notes, bpm=120, max_width=70))
    assert len(r) == 8  # 1行2小節 x 2グループ x 4弦
    assert all(len(l) <= 70 for l in r)
    assert all(l.endswith("|") for l in r)


def test_empty():
    out = to_text_tab([])
    assert len(rows(out)) == 4


def test_unassignable_note_in_annotation():
    out = to_text_tab([TabNote(0.0, 20), TabNote(0.0, 28, 0, 0)])
    assert "割当不可" in out and "MIDI 20" in out
    assert out.count("0") >= 1
    assert all("MIDI" not in l for l in rows(out))


def test_invalid_args():
    import pytest

    with pytest.raises(ValueError):
        to_text_tab([], bpm=0)
