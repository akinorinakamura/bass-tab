import sys

import pytest

from bass_tab.export import MissingDependencyError, _gp_layout, to_gp, to_text_tab
from bass_tab.fingering import assign_fingering
from bass_tab.models import Assignment, Note


def TabNote(start, pitch, string, fret):
    """string は 0 = 最低弦（E）で書いた旧表記。4弦ベースなら 4 - string が弦番号。"""
    return Assignment(Note(start, 0.1, pitch), 4 - string, fret)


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
    out = to_text_tab([TabNote(0.0, 28, 0, 0)], unplayable=[Note(0.0, 0.1, 20)])
    assert "割当不可" in out and "MIDI 20" in out
    assert out.count("0") >= 1
    assert all("MIDI" not in l for l in rows(out))


def test_invalid_args():
    import pytest

    with pytest.raises(ValueError):
        to_text_tab([], bpm=0)


def test_pipeline_open_strings_land_on_correct_rows():
    # ノート列 → 割り当て → テキストTAB を通しで確認
    res = assign_fingering([Note(0.0, 0.1, 28), Note(0.5, 0.1, 43)])  # E1 開放 / G2 開放
    r = rows(to_text_tab(res.assignments, res.unplayable))
    assert [l[0] for l in r] == ["G", "D", "A", "E"]
    assert r[3].startswith("E|0")  # E1 は一番下の E 弦
    assert "0" in r[0] and "0" not in r[1] and "0" not in r[2]  # G2 は一番上の G 弦
    assert r[0].index("0") > r[3].index("0")  # G2 は後の時刻


def test_pipeline_passes_unplayable():
    res = assign_fingering([Note(0.0, 0.1, 20), Note(0.0, 0.1, 40)])
    out = to_text_tab(res.assignments, res.unplayable)
    assert "MIDI 20" in out


# --- Guitar Pro 出力 ---
def test_gp_layout_matches_text_tab_positions():
    """PyGuitarPro なしで検証できる: .gp の配置は、テキストTABの小節位置・列位置と一致する。"""
    notes = [
        TabNote(0.0, 28, 0, 0),
        TabNote(0.125, 45, 1, 5),
        TabNote(2.0, 43, 3, 0),
        TabNote(2.25, 40, 0, 12),
        Assignment(Note(0.5, 0.1, 99), 9, 3),  # 範囲外の弦は両方で除外
    ]
    by_step, n_bars = _gp_layout(notes, 120, 16, 4)
    text = to_text_tab(notes, bpm=120, max_width=10_000)  # 折り返しなし
    # テキストTABから (小節, 列, 弦, フレット) を復元する
    r = rows(text)
    n_text_bars = r[0].count("|") - 1
    assert n_bars == n_text_bars == 2
    cell = 3  # フレット2桁 + 余白1
    from_text = set()
    for s_idx, line in enumerate(r):
        bars = line.split("|")[1:-1]
        for b, bar in enumerate(bars):
            for col in range(16):
                tok = bar[col * cell : (col + 1) * cell].strip("-")
                if tok:
                    from_text.add((b, col, s_idx + 1, int(tok)))
    from_gp = {
        (step // 16, step % 16, string, fret)
        for step, frets in by_step.items()
        for string, fret in frets.items()
    }
    assert from_gp == from_text and len(from_gp) == 4


def _gp_notes(song):
    """(小節index, 小節内の拍位置(tick), 弦, フレット) の一覧。"""
    out = []
    for m in song.tracks[0].measures:
        for b in m.voices[0].beats:
            for n in b.notes:
                out.append((m.number - 1, b.start - m.start, n.string, n.value))
    return out


def test_to_gp_roundtrip(tmp_path):
    gp = pytest.importorskip("guitarpro")
    notes = [
        TabNote(0.0, 28, 0, 0),
        TabNote(0.125, 45, 1, 5),
        TabNote(2.0, 43, 3, 0),  # 小節2の頭
        TabNote(2.25, 40, 0, 12),
    ]
    path = tmp_path / "out.gp"
    to_gp(notes, 120, path)
    song = gp.parse(str(path))
    assert song.tempo == 120
    track = song.tracks[0]
    assert [(s.number, s.value) for s in track.strings] == [(1, 43), (2, 38), (3, 33), (4, 28)]
    q = gp.Duration.quarterTime // 4
    assert sorted(_gp_notes(song)) == [
        (0, 0, 4, 0),
        (0, q, 3, 5),
        (1, 0, 1, 0),
        (1, 2 * q, 4, 12),
    ]


def test_to_gp_skips_unplayable(tmp_path):
    gp = pytest.importorskip("guitarpro")
    notes = [TabNote(0.0, 28, 0, 0), Assignment(Note(0.5, 0.1, 99), 9, 3), Assignment(Note(1.0, 0.1, 30), 4, -1)]
    path = tmp_path / "o.gp"
    to_gp(notes, 120, path)
    assert len(_gp_notes(gp.parse(str(path)))) == 1


def test_to_gp_empty(tmp_path):
    gp = pytest.importorskip("guitarpro")
    path = tmp_path / "e.gp"
    to_gp([], 100, path)
    assert _gp_notes(gp.parse(str(path))) == []


def test_to_gp_missing_dependency(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "guitarpro", None)  # import が ImportError になる
    with pytest.raises(MissingDependencyError, match="PyGuitarPro"):
        to_gp([TabNote(0.0, 28, 0, 0)], 120, tmp_path / "x.gp")
    assert not (tmp_path / "x.gp").exists()


# --- PyGuitarPro のスタブによる検証（CI に PyGuitarPro がなくても to_gp の本体を実行する）---
def _make_fake_guitarpro():
    import types
    from types import SimpleNamespace as NS

    m = types.ModuleType("guitarpro")

    class Duration:
        quarterTime = 960

        def __init__(self, value=4):
            self.value = value

    class GuitarString:
        def __init__(self, number, value):
            self.number, self.value = number, value

    class MeasureHeader:
        def __init__(self):
            self.number = 0
            self.start = 0
            self.timeSignature = NS(numerator=4, denominator=Duration())
            self.tempo = NS(value=120)

    class Voice:
        def __init__(self):
            self.beats = []

    class Measure:
        def __init__(self, track, header):
            self.track, self.header = track, header
            self.voices = [Voice(), Voice()]

    class Beat:
        def __init__(self, voice):
            self.voice, self.notes, self.start = voice, [], 0
            self.duration, self.status = None, None

    class Note:
        def __init__(self, beat, value=0, string=0):
            self.beat, self.value, self.string = beat, value, string

    class Song:
        def __init__(self):
            self.tempo = 120
            self.tracks = [NS(name="", fretCount=24, strings=[], measures=[])]
            self.measureHeaders = [MeasureHeader()]

    written = {}

    def write(song, path, version=None):
        written.update(song=song, path=path, version=version)

    m.Duration, m.GuitarString, m.MeasureHeader = Duration, GuitarString, MeasureHeader
    m.Measure, m.Beat, m.Note, m.Song = Measure, Beat, Note, Song
    m.BeatStatus = NS(normal="normal", rest="rest")
    m.write = write
    return m, written


def test_to_gp_with_stub_module(tmp_path, monkeypatch):
    fake, written = _make_fake_guitarpro()
    monkeypatch.setitem(sys.modules, "guitarpro", fake)
    notes = [
        TabNote(0.0, 28, 0, 0),
        TabNote(0.125, 45, 1, 5),
        TabNote(2.0, 43, 3, 0),
        TabNote(2.25, 40, 0, 12),
        Assignment(Note(0.5, 0.1, 99), 9, 3),  # 割当不可は含まれない
    ]
    path = tmp_path / "s.gp"
    to_gp(notes, 120, path)

    song = written["song"]
    assert written["path"] == str(path) and written["version"] == (5, 1, 0)
    assert song.tempo == 120
    track = song.tracks[0]
    assert [(s.number, s.value) for s in track.strings] == [(1, 43), (2, 38), (3, 33), (4, 28)]
    assert len(track.strings) == 4
    assert len(song.measureHeaders) == len(track.measures) == 2
    assert all(h.tempo.value == 120 for h in song.measureHeaders)
    q = fake.Duration.quarterTime // 4
    got = []
    for i, meas in enumerate(track.measures):
        beats = meas.voices[0].beats
        assert len(beats) == 16
        assert all(b.duration.value == 16 for b in beats)
        for b in beats:
            assert b.status == ("normal" if b.notes else "rest")
            for n in b.notes:
                got.append((i, b.start - meas.header.start, n.string, n.value))
    assert sorted(got) == [(0, 0, 4, 0), (0, q, 3, 5), (1, 0, 1, 0), (1, 2 * q, 4, 12)]
