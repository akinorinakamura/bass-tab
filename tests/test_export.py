import re

import pytest

from bass_tab.export import to_text_tab
from bass_tab.fingering import assign_fingering
from bass_tab.models import Assignment, Note


def TabNote(start, pitch, string, fret):
    """string は 0 = 最低弦（E）で書いた旧表記。4弦ベースなら 4 - string が弦番号。"""
    return Assignment(Note(start, 0.1, pitch), 4 - string, fret)


# bpm=120 → 16分音符 = 0.125秒、1小節(4/4) = 16列


def rows(text):
    return [l for l in text.splitlines() if "|" in l and not l.startswith("#")]


def number_lines(text):
    return [l for l in text.splitlines() if l and "|" not in l and not l.startswith("#")]


def test_bar_numbers_above_each_bar_start_per_line():
    notes = [TabNote(i * 2.0, 28, 0, 1) for i in range(4)]
    out = to_text_tab(notes, bpm=120, max_width=70)
    nl = number_lines(out)
    assert len(nl) == 2
    bar_w = 16 * 2 + 1
    assert nl[0].split() == ["1", "2"] and nl[1].split() == ["3", "4"]
    assert nl[0].index("1") == 2 and nl[0].index("2") == 2 + bar_w
    assert nl[1].index("3") == 2
    assert all(len(l) <= 70 for l in out.splitlines())


def test_bar_numbers_two_digits_do_not_overlap():
    notes = [TabNote(i * 2.0, 28, 0, 1) for i in range(12)]
    nl = number_lines(to_text_tab(notes, bpm=120, max_width=1000))
    assert nl[0].split() == [str(i) for i in range(1, 13)]


def test_bar_numbers_empty_has_one_bar():
    assert number_lines(to_text_tab([])) == ["  1"]


def test_four_rows_high_to_low():
    r = rows(to_text_tab([TabNote(0.0, 28, 0, 0)]))
    assert [l[0] for l in r] == ["G", "D", "A", "E"]
    assert r[3].startswith("E|0")


def test_two_digit_alignment():
    notes = [TabNote(0.0, 40, 0, 12), TabNote(0.125, 45, 1, 5)]
    r = rows(to_text_tab(notes))
    assert r[3].startswith("E|12-")
    assert r[2].startswith("A|.--5")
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
    assert "# 割当不可の音:\n#   小節 1（0.00秒）: G#0\n" in out
    assert all("G#0" not in l for l in rows(out))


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
    assert "小節 1（0.00秒）: G#0" in out


# --- オフセット・ビート列に沿った量子化 ---


def _first_cols(text, n=1):
    """最低弦(E)行で、音のある列(0始まり)を返す。1列=cell文字。"""
    row = rows(text)[3].split("|", 1)[1].replace("|", "")
    return [i for i, ch in enumerate(row) if ch not in "-."]


def test_leading_silence_offset_puts_first_note_on_bar_start():
    # 1.0秒の無音のあとに最初の音。offset=1.0 なら小節頭（列0）に入る
    notes = [TabNote(1.0, 28, 0, 0), TabNote(1.5, 28, 0, 0)]
    cols_no_offset = _first_cols(to_text_tab(notes, bpm=120))
    cols = _first_cols(to_text_tab(notes, bpm=120, offset=1.0))
    assert cols_no_offset[0] != 0
    assert cols[0] == 0
    assert cols[1] == 4 * 2  # 0.5秒 = 2拍 = 8列（cell=2文字なので列番号は文字位置）


def test_offset_invalid_falls_back_to_zero():
    notes = [TabNote(0.5, 28, 0, 0)]
    base = to_text_tab(notes, bpm=120)
    assert to_text_tab(notes, bpm=120, offset=float("nan")) == base
    assert to_text_tab(notes, bpm=120, offset=-1.0) == base


def test_bpm_error_does_not_drift_with_beat_times():
    # 実際のテンポは 120BPM より3%遅い。ビート列があれば300拍後でも同じ列に入る
    true_beat = 0.5 / 0.97
    beats = [1.0 + i * true_beat for i in range(300)]
    notes = [TabNote(beats[i], 28, 0, 0) for i in (0, 4, 100, 200, 296)]
    # 固定グリッドだと後ろの音は大きくずれる
    fixed_steps = [round((n.note.start - 1.0) / 0.125) for n in notes]
    assert fixed_steps[-1] != 296 * 4
    text = to_text_tab(notes, bpm=120, beat_times=beats, max_width=100000, collapse_rests=False)
    row = rows(text)[3].split("|", 1)[1]
    flat = row.replace("|", "")
    cols = [i // 2 for i, ch in enumerate(flat) if ch not in "-."]
    assert cols == [0, 16, 400, 800, 1184]


def test_beats_are_ignored_when_not_increasing():
    notes = [TabNote(0.5, 28, 0, 0)]
    assert to_text_tab(notes, bpm=120, beat_times=[1.0, 0.5]) == to_text_tab(notes, bpm=120)


def _fret_cols(text, row=3):
    flat = "".join(rows(text)[row].split("|", 1)[1].split("|"))
    return [i // 2 for i, ch in enumerate(flat) if ch not in "-."]


def test_notes_before_first_beat_are_not_collapsed():
    # offset より前の音が列0に潰れて消えないこと（先頭に小節が足され、拍位置は保たれる）
    notes = [TabNote(1.0 + i * 0.25, 28, 0, i) for i in range(4)]
    notes.append(TabNote(2.0, 28, 0, 5))
    text = to_text_tab(notes, bpm=120, offset=2.0, max_width=100000)
    assert _fret_cols(text) == [8, 10, 12, 14, 16]


def test_notes_before_first_beat_with_beat_times():
    beats = [2.0 + i * 0.5 for i in range(8)]
    notes = [TabNote(1.0, 28, 0, 1), TabNote(1.5, 28, 0, 2), TabNote(2.0, 28, 0, 3)]
    text = to_text_tab(notes, bpm=120, beat_times=beats, max_width=100000)
    assert _fret_cols(text) == [8, 12, 16]


def test_same_string_same_column_moves_to_next_column():
    # 0.0秒 と 0.03秒 は同じ16分列に量子化される（同じ弦）
    notes = [TabNote(0.0, 28, 0, 0), TabNote(0.03, 29, 0, 1)]
    out = to_text_tab(notes)
    assert "省いた音" not in out and "割当不可" not in out
    assert rows(out)[3].startswith("E|0-1-")


def test_same_string_within_chord_tolerance_is_reported_as_omitted():
    out = to_text_tab([TabNote(0.0, 28, 0, 0), TabNote(0.01, 29, 0, 1)])
    assert "同じ列に収まらず省いた音" in out and "小節 1（0.01秒）: F1" in out
    assert "割当不可" not in out
    assert rows(out)[3].startswith("E|0---")


def test_same_column_different_strings_not_collision():
    out = to_text_tab([TabNote(0.0, 28, 0, 0), TabNote(0.03, 33, 1, 0)])
    assert "割当不可" not in out


# --- ヘッダ行 ---

from bass_tab.export import format_header
from bass_tab.models import FIVE_STRING_TUNING


def test_header_default():
    assert format_header(120) == "# BPM: 120 / 拍子: 4/4 / 調弦: E1 A1 D2 G2"


def test_header_auto_note_only_when_auto():
    assert "自動検出" not in format_header(120)
    auto = format_header(120, bpm_auto=True)
    assert "自動検出" in auto and "--bpm" in auto


def test_header_time_signature_and_tunings():
    assert "拍子: 6/8" in format_header(90, 6, 8)
    assert "調弦: B0 E1 A1 D2 G2" in format_header(90, tuning=FIVE_STRING_TUNING)
    assert "調弦: D1 A1 D2 G2" in format_header(90, tuning=(26, 33, 38, 43))


def test_to_text_tab_first_line_is_header_and_body_unchanged():
    notes = [TabNote(0.0, 28, 0, 0)]
    out = to_text_tab(notes, bpm=120)
    first, _, body = out.partition("\n")
    assert first == format_header(120)
    assert body.splitlines()[0].strip() == "1"  # 小節番号行以降は従来どおり


# --- 音の長さ（持続） ---

from bass_tab.export import quantize_note  # noqa: E402


def _long(start, dur, string_idx, fret, pitch=28):
    return Assignment(Note(start, dur, pitch), 4 - string_idx, fret)


def test_quantize_note_basic():
    # bpm=120: 16分 = 0.125秒
    assert quantize_note(0.0, 0.5, 120) == (0, 4)
    assert quantize_note(0.25, 0.125, 120) == (2, 1)


def test_quantize_note_zero_and_tiny_duration_is_one_column():
    assert quantize_note(0.5, 0.0, 120) == (4, 1)
    assert quantize_note(0.5, 0.01, 120) == (4, 1)
    assert quantize_note(0.5, -1.0, 120) == (4, 1)


def test_quantize_note_across_bar_line():
    # 小節（16列=2秒）をまたぐ: 1.75秒から 0.5秒 → 列14から4列（列18まで）
    assert quantize_note(1.75, 0.5, 120) == (14, 4)


def test_quantize_note_uses_offset_and_beats():
    assert quantize_note(1.0, 0.5, 120, offset=0.5) == (4, 4)
    assert quantize_note(1.0, 1.0, 120, beat_times=[0.0, 0.6, 1.2, 1.8, 2.4]) == (7, 6)


def test_quantize_note_rejects_bad_bpm():
    import pytest

    with pytest.raises(ValueError):
        quantize_note(0, 1, 0)


def test_duration_off_matches_default():
    notes = [_long(0.0, 0.5, 0, 1), _long(1.0, 0.1, 1, 3)]
    assert to_text_tab(notes, bpm=120) == to_text_tab(notes, bpm=120, show_duration=False)
    assert "=" not in to_text_tab(notes, bpm=120)


def test_duration_quarter_note_has_sustain_without_collision():
    notes = [_long(0.0, 0.5, 0, 1), _long(0.5, 0.125, 0, 3)]
    out = to_text_tab(notes, bpm=120, show_duration=True)
    row = next(r for r in rows(out) if r.startswith("E"))
    body = row.split("|", 1)[1]
    assert body.startswith("1=" + "=" * 6)  # 4列 × 幅2
    assert body[8:10] == "3-"


def test_duration_sixteenth_note_unchanged():
    notes = [_long(0.0, 0.125, 0, 1), _long(1.0, 0.05, 1, 3)]
    assert to_text_tab(notes, bpm=120, show_duration=True) == to_text_tab(notes, bpm=120)


def test_duration_stops_before_next_note_on_same_string():
    notes = [_long(0.0, 2.0, 0, 1), _long(0.25, 0.125, 0, 5)]
    out = to_text_tab(notes, bpm=120, show_duration=True)
    body = next(r for r in rows(out) if r.startswith("E")).split("|", 1)[1]
    assert body[:4] == "1==="  # 列0-1 は持続
    assert body[4] == "5"


def test_duration_other_string_does_not_limit():
    notes = [_long(0.0, 0.5, 0, 1), _long(0.125, 0.125, 1, 3, 33)]
    out = to_text_tab(notes, bpm=120, show_duration=True)
    body = next(r for r in rows(out) if r.startswith("E")).split("|", 1)[1]
    assert body[:8] == "1======="


def test_duration_crosses_bar_line():
    notes = [_long(1.75, 0.5, 0, 1)]
    out = to_text_tab(notes, bpm=120, show_duration=True, max_width=200)
    body = next(r for r in rows(out) if r.startswith("E")).split("|", 1)[1]
    bars = body.split("|")
    assert bars[0].endswith("1===")
    assert bars[1].startswith("=" * 4)


def _g(start, string=1, fret=0):
    return Assignment(Note(start, 0.1, 40), string, fret)


def test_grid_default_is_unchanged():
    a = [_g(0.0), _g(0.3, 2, 3)]
    assert to_text_tab(a, bpm=120) == to_text_tab(a, bpm=120, grid=16)


def test_grid_8_vs_16_columns_and_nearest():
    assert quantize_note(0.35, 0.2, 120, grid=16) == (3, 1)
    assert quantize_note(0.35, 0.2, 120, grid=8) == (1, 1)
    a = [_g(0.0)]
    r8 = rows(to_text_tab(a, bpm=120, grid=8))[0]
    r16 = rows(to_text_tab(a, bpm=120, grid=16))[0]
    assert len(r8) < len(r16)


def test_grid_12_triplets_even_columns():
    # 120BPM: 3連8分は 1/6 秒ごと → 列 0,1,2,3
    assert [quantize_note(i / 6, 0.1, 120, grid=12)[0] for i in range(4)] == [0, 1, 2, 3]


def test_grid_12_bar_width_in_34_and_68():
    for n, d in ((3, 4), (6, 8)):
        row = rows(to_text_tab([_g(0.0)], bpm=120, beats_per_bar=n, beat_unit=d, grid=12))[0]
        bar = row.split("|")[1]
        assert len(bar) == n * 12 // d * 2  # 1列 = 2文字（フレット1桁 + 余白）


def test_grid_invalid_values():
    import pytest

    for g in (0, 7):
        with pytest.raises(ValueError, match="8, 12, 16"):
            quantize_note(0, 1, 120, grid=g)
        with pytest.raises(ValueError, match="8, 12, 16"):
            to_text_tab([], grid=g)


def test_grid_collision_not_silently_dropped():
    out = to_text_tab([_g(0.0), _g(0.1)], bpm=120, grid=8)
    assert _fret_cols(out, row=0) == [0, 1]


def _bass_row(text):
    return [l for l in rows(text)][3]  # 最低弦の行


def test_repeated_same_fret_after_sustain_has_separator():
    # 0秒から2列(0.25秒)持続 → 同じ弦・同じフレットが2列目に続く
    notes = [_long(0.0, 0.25, 0, 3), _long(0.25, 0.125, 0, 3)]
    row = _bass_row(to_text_tab(notes, bpm=120, show_duration=True))
    assert row.startswith("E|3=" + "=-" + "3-")  # 持続の最後に区切り
    assert "3=3" not in row


def test_sustain_into_different_fret_unchanged():
    notes = [_long(0.0, 0.25, 0, 3), _long(0.25, 0.125, 0, 5)]
    row = _bass_row(to_text_tab(notes, bpm=120, show_duration=True))
    assert row.startswith("E|3===5-")


def test_repeated_notes_without_sustain_are_separated():
    notes = [_long(0.0, 0.1, 0, 3), _long(0.125, 0.1, 0, 3)]
    row = _bass_row(to_text_tab(notes, bpm=120, show_duration=True))
    assert row.startswith("E|3-3-")


def test_quantize_note_extrapolation_ignores_short_last_interval():
    # 120BPM（0.5秒/拍）の規則的なビート列で、最後の間隔だけ極端に短い
    beats = [0.0, 0.5, 1.0, 1.5, 2.0, 2.011]
    # 最後のビート(2.011)の1拍後（2.511秒）は拍位置 6.0 → 列 24 付近
    start, _ = quantize_note(2.511, 0.1, 120, beat_times=beats)
    assert 23 <= start <= 25


def test_quantize_note_extrapolation_unchanged_for_regular_beats():
    beats = [0.0, 0.5, 1.0, 1.5]
    assert quantize_note(2.0, 0.25, 120, beat_times=beats) == (16, 2)


def _read_smf(data):
    """テスト用の最小SMFリーダー。(分解能, テンポ(us/拍), [(on_tick, off_tick, note)]) を返す。"""
    import struct

    assert data[:4] == b"MThd"
    _, fmt, ntrk, div = struct.unpack(">IHHH", data[4:14])
    assert (fmt, ntrk) == (0, 1) and data[14:18] == b"MTrk"
    (length,) = struct.unpack(">I", data[18:22])
    trk = data[22 : 22 + length]
    i, tick, tempo, open_, out = 0, 0, None, {}, []
    while i < len(trk):
        d = 0
        while True:
            b = trk[i]
            i += 1
            d = (d << 7) | (b & 0x7F)
            if not b & 0x80:
                break
        tick += d
        if trk[i] == 0xFF:
            kind, ln = trk[i + 1], trk[i + 2]
            if kind == 0x51:
                tempo = int.from_bytes(trk[i + 3 : i + 6], "big")
            i += 3 + ln
        else:
            st, note, vel = trk[i], trk[i + 1], trk[i + 2]
            i += 3
            if st == 0x90 and vel:
                open_[note] = tick
            else:
                out.append((open_.pop(note), tick, note))
    return div, tempo, sorted(out)


def test_to_midi_bytes_round_trip():
    from bass_tab.export import to_midi_bytes
    from bass_tab.models import Note

    notes = [Note(0.0, 0.5, 33), Note(0.5, 0.25, 40), Note(1.0, 1.0, 28)]
    div, tempo, got = _read_smf(to_midi_bytes(notes, 120.0))
    assert tempo == 500000
    t = div * 2  # 120BPM: 1秒 = 2拍
    assert got == [(0, t // 2, 33), (t // 2, t // 2 + t // 4, 40), (t, t * 2, 28)]


def test_to_midi_bytes_offset_shifts_first_beat_to_tick_zero():
    from bass_tab.export import to_midi_bytes
    from bass_tab.models import Note

    notes = [Note(1.0, 0.5, 33), Note(1.5, 0.5, 40)]
    div, _, got = _read_smf(to_midi_bytes(notes, 120.0, offset=1.0))
    assert got == [(0, div, 33), (div, div * 2, 40)]
    # offset=0 は従来と同じバイト列
    assert to_midi_bytes(notes, 120.0, offset=0.0) == to_midi_bytes(notes, 120.0)


def test_to_midi_bytes_same_pitch_overlap_keeps_second_note_length():
    from bass_tab.export import to_midi_bytes
    from bass_tab.models import Note

    notes = [Note(0.0, 1.0, 33), Note(0.5, 0.5, 33)]
    div, _, got = _read_smf(to_midi_bytes(notes, 120.0))
    t = div * 2
    assert got == [(0, t // 2, 33), (t // 2, t, 33)]


def test_to_midi_bytes_notes_before_offset_keep_spacing_and_shift_by_bars():
    from bass_tab.export import to_midi_bytes
    from bass_tab.models import Note

    # 120BPM: 1秒 = 2拍。offset=1.0 より前に 0.0 / 0.5 秒の音がある
    notes = [Note(0.0, 0.25, 33), Note(0.5, 0.25, 40), Note(1.0, 0.5, 28)]
    div, _, got = _read_smf(to_midi_bytes(notes, 120.0, offset=1.0))
    bar = div * 4  # 4/4 の1小節
    # 全体が1小節ぶん後ろにずれ、相対間隔は保たれる（tick 0 に潰れない）
    assert got == [
        (bar - 2 * div, bar - 2 * div + div // 2, 33),
        (bar - div, bar - div + div // 2, 40),
        (bar, bar + div, 28),
    ]
    # 3/4 ではずらし量が3拍
    div, _, got3 = _read_smf(to_midi_bytes(notes, 120.0, offset=1.0, beats_per_bar=3, beat_unit=4))
    assert got3[-1][0] == div * 3


def test_to_midi_bytes_bar_start_matches_text_tab():
    from bass_tab.export import note_bar_numbers, to_midi_bytes
    from bass_tab.models import Note

    notes = [Note(0.0, 0.25, 33), Note(0.5, 0.25, 40), Note(1.0, 0.5, 28), Note(3.0, 0.5, 33)]
    div, _, got = _read_smf(to_midi_bytes(notes, 120.0, offset=1.0))
    bars = note_bar_numbers([n.start for n in notes], 120.0, offset=1.0)
    # 開始時刻が全て異なるので、got（ソート済み）はノート順と一対一に対応する
    assert [m for _, _, m in got] == [n.midi for n in notes]
    for (start, _, _), bar_no in zip(got, bars):
        assert start // (div * 4) + 1 == bar_no
    assert min(s for s, _, _ in got) >= 0


def test_to_midi_bytes_slightly_early_note_does_not_shift():
    from bass_tab.export import note_bar_numbers, to_midi_bytes
    from bass_tab.models import Note

    # 120BPM: 16分音符=0.125秒。最初のビート(1.0秒)の40ms前 → TABでは step 0 に丸められる
    notes = [Note(0.96, 0.25, 33), Note(1.5, 0.5, 40)]
    div, _, got = _read_smf(to_midi_bytes(notes, 120.0, offset=1.0))
    assert got[0][0] == 0  # ずらさず tick 0 に切り詰め
    assert got[1][0] == div
    bars = note_bar_numbers([n.start for n in notes], 120.0, offset=1.0)
    assert bars == [1, 1]
    assert [s // (div * 4) + 1 for s, _, _ in got] == bars


def test_to_midi_bytes_rejects_empty():
    import pytest

    from bass_tab.export import to_midi_bytes

    with pytest.raises(ValueError):
        to_midi_bytes([], 120.0)


def test_to_text_tab_rejects_huge_start():
    import pytest

    a = Assignment(note=Note(start=1e9, duration=0.5, midi=40), string=1, fret=0)
    with pytest.raises(ValueError, match="小節数"):
        to_text_tab([a], [], bpm=120.0)


@pytest.mark.parametrize("grid, steps_per_beat", [(8, 2), (12, 3), (16, 4)])
def test_grid_output_unchanged(grid, steps_per_beat):
    # bpm=120 → 1拍 = 0.5秒。2音目は1拍後の列に置かれ、4/4 の1小節は grid 列
    notes = [TabNote(0.0, 28, 0, 3), TabNote(0.5, 33, 1, 5)]
    r = rows(to_text_tab(notes, bpm=120, max_width=1000, grid=grid))
    empty_cols = [".-" if c % steps_per_beat == 0 else "--" for c in range(grid)]
    empty = "".join(empty_cols)
    e_cols = list(empty_cols)
    e_cols[0] = "3-"
    a_cols = list(empty_cols)
    a_cols[steps_per_beat] = "5-"
    assert r == [
        "G|" + empty + "|",
        "D|" + empty + "|",
        "A|" + "".join(a_cols) + "|",
        "E|" + "".join(e_cols) + "|",
    ]


# --- 拍の区切り（空き列の拍の頭に「.」） ---


def _empty_row_dots(text, cell=2):
    """空の曲の1行目(G弦)から、「.」のある列番号を返す。"""
    row = rows(text)[0].split("|", 1)[1].split("|")[0]
    return [i // cell for i, ch in enumerate(row) if ch == "."]


@pytest.mark.parametrize(
    "bpb, unit, grid, expected",
    [
        (4, 4, 16, [0, 4, 8, 12]),
        (3, 4, 16, [0, 4, 8]),
        (6, 8, 16, [0, 6]),  # 複合拍子: 付点4分ごと
        (6, 8, 8, [0, 3]),
        (4, 4, 8, [0, 2, 4, 6]),
        (4, 4, 12, [0, 3, 6, 9]),
        (3, 4, 12, [0, 3, 6]),
    ],
)
def test_beat_marks_positions(bpb, unit, grid, expected):
    out = to_text_tab([], beats_per_bar=bpb, beat_unit=unit, grid=grid)
    assert _empty_row_dots(out) == expected


def test_beat_marks_keep_row_lengths_and_note_wins():
    notes = [TabNote(0.0, 28, 0, 12), TabNote(0.5, 28, 0, 3)]
    r = rows(to_text_tab(notes, bpm=120))
    assert len({len(l) for l in r}) == 1
    assert r[3].startswith("E|12-")  # 拍の頭でも音があれば音が優先
    assert r[3][2 + 3 * 4 :].startswith("3--")  # 1拍後(4列目、cell=3)の音も同様
    assert r[3].count(".") == 2  # 残り2拍の頭だけが「.」


def test_beat_marks_consistent_across_wrap():
    notes = [TabNote(i * 2.0, 28, 0, 1) for i in range(4)]
    wrapped = rows(to_text_tab(notes, bpm=120, max_width=70))
    assert len({len(l) for l in wrapped}) == 1
    bars = [b for l in wrapped[3::4] for b in l[2:].split("|")[:-1]]
    assert len(bars) == 4
    assert all(b[8] == "." and b[16] == "." and b[24] == "." for b in bars)


# --- note_bar_numbers（警告の小節番号と TAB の小節を一致させる）---
from bass_tab.cli import format_hard_passages  # noqa: E402
from bass_tab.export import note_bar_numbers  # noqa: E402


def _bar_of_fret(text, fret):
    """TAB 本文から、指定フレットの音がある小節番号（1始まり）を探す。"""
    bar = 0
    for line in rows(text):
        if not line.startswith("A|"):  # テストの音は string=3（上から3本目 = A弦）
            continue
        for part in line.split("|")[1:]:
            if not part:
                continue
            bar += 1
            if str(fret) in part.replace("=", "-").replace(".", "-"):
                return bar
    return None


def test_note_bar_numbers_constant_bpm_regression():
    # bpm=120, 4/4 → 1小節 2秒。従来の (start-offset)//bar_seconds + 1 と同じ
    starts = [0.0, 1.9, 2.0, 5.0, 6.1]
    assert note_bar_numbers(starts, 120, offset=0.0) == [1, 1, 2, 3, 4]
    assert note_bar_numbers([1.5, 3.6], 120, offset=1.0) == [1, 2]


def test_note_bar_numbers_match_tab_with_beat_times():
    # ビート間隔 0.6 秒（実テンポ 100）なのに bpm=120 として渡した場合でも、TAB と一致する
    beats = [0.5 + 0.6 * i for i in range(60)]
    starts = [0.5 + 2.4 * k + 0.1 for k in range(8)]  # 4拍ごと = 小節頭の少し後
    notes = [Assignment(Note(s, 0.1, 28), 3, k + 1) for k, s in enumerate(starts)]
    out = to_text_tab(notes, bpm=120, beat_times=beats, offset=0.5, max_width=400)
    expected = [_bar_of_fret(out, k + 1) for k in range(8)]
    assert note_bar_numbers(starts, 120, offset=0.5, beat_times=beats) == expected
    assert expected == [1, 2, 3, 4, 5, 6, 7, 8]


def test_note_bar_numbers_match_tab_with_notes_before_first_beat():
    beats = [2.0 + 0.5 * i for i in range(40)]
    starts = [0.5, 2.1, 6.1]  # 先頭の音は最初のビートより前
    notes = [Assignment(Note(s, 0.1, 28), 3, k + 1) for k, s in enumerate(starts)]
    out = to_text_tab(notes, bpm=120, beat_times=beats, offset=2.0, max_width=400)
    expected = [_bar_of_fret(out, k + 1) for k in range(3)]
    assert note_bar_numbers(starts, 120, offset=2.0, beat_times=beats) == expected
    assert expected[0] == 1 and expected[1] > 1


def test_format_hard_passages_uses_tab_bars():
    from bass_tab.fingering import HardPassage

    beats = [0.6 * i for i in range(60)]
    msg = format_hard_passages([HardPassage(start=4.9, kind="shift", amount=8)], 120, 0.0, 4, 4, beats, 16)
    assert "小節の目安: 3）" in msg  # ビート間隔 0.6秒 → 2.4秒/小節 → 4.9秒は3小節目


# --- 休符・持続・連打の表記（ゴールデン） ---
from tests.fixtures import golden_tab  # noqa: E402


def test_golden_text_tab_4_4():
    out = to_text_tab(golden_tab.NOTES_4_4, bpm=120, show_duration=True)
    assert out == golden_tab.TAB_4_4


def test_golden_text_tab_3_4():
    out = to_text_tab(golden_tab.NOTES_3_4, bpm=120, beats_per_bar=3, show_duration=True)
    assert out == golden_tab.TAB_3_4


def test_golden_text_tab_is_deterministic():
    kw = dict(bpm=120, show_duration=True)
    assert to_text_tab(golden_tab.NOTES_4_4, **kw) == to_text_tab(golden_tab.NOTES_4_4, **kw)
    kw3 = dict(bpm=120, beats_per_bar=3, show_duration=True)
    assert to_text_tab(golden_tab.NOTES_3_4, **kw3) == to_text_tab(golden_tab.NOTES_3_4, **kw3)


def test_width_40_all_lines_fit_and_no_note_lost():
    # 2桁フレットだと1小節(16列 x 3 + 1 = 49文字 + 先頭2文字)は幅40に収まらない → 小節の途中で分割
    notes = [TabNote(i * 0.125, 28, 0, 10 + i % 10) for i in range(40)]
    out = to_text_tab(notes, bpm=120, max_width=40)
    assert all(len(l) <= 40 for l in out.splitlines())
    r = rows(out)
    e_rows = [l for l in r if l.startswith("E|")]
    assert any(l.endswith(">") for l in e_rows)
    # 断片をつなぎ直すと、全ノートが1回ずつ現れる（連結後の列に戻る）
    joined = "".join(l[2:-1] for l in e_rows)
    frets = [joined[i : i + 3].strip(".-") for i in range(0, len(joined), 3)]
    assert [f for f in frets if f] == [str(10 + i % 10) for i in range(40)]
    # 小節番号は最初の断片にだけ付く
    assert number_lines(out)[0].split() == ["1"]


def test_width_40_split_bar_ends_with_bar_line_on_last_piece():
    out = to_text_tab([TabNote(0.0, 28, 0, 12)], bpm=120, max_width=40)
    e_rows = [l for l in rows(out) if l.startswith("E|")]
    assert [l[-1] for l in e_rows] == [">", "|"]


def test_default_width_unchanged_for_normal_bars():
    notes = [TabNote(i * 2.0, 28, 0, 1) for i in range(4)]
    assert ">" not in to_text_tab(notes, bpm=120)


# --- 連続する空小節のまとめ表示 ---
# bpm=120, 4/4 → 1小節 2秒


def test_consecutive_empty_bars_are_collapsed_and_numbers_kept():
    notes = [TabNote(0.0, 28, 0, 1), TabNote(8.0, 28, 0, 3)]  # 1小節目と5小節目
    out = to_text_tab(notes, bpm=120, max_width=1000)
    lines = out.splitlines()
    assert lines.count("(3小節休み)") == 1
    assert [l.split() for l in number_lines(out) if not l.startswith("(")] == [["1"], ["5"]]
    assert lines.index("(3小節休み)") < lines.index("  5")
    assert sum(l.count("|") - 1 for l in rows(out) if l.startswith("E|")) == 2


def test_single_empty_bar_is_not_collapsed():
    notes = [TabNote(0.0, 28, 0, 1), TabNote(4.0, 28, 0, 3)]  # 2小節目だけ空
    out = to_text_tab(notes, bpm=120, max_width=1000)
    assert "小節休み" not in out
    assert number_lines(out)[0].split() == ["1", "2", "3"]


def test_leading_empty_bars_are_collapsed():
    out = to_text_tab([TabNote(4.0, 28, 0, 1)], bpm=120)
    assert out.splitlines()[1] == "(2小節休み)"
    assert number_lines(out)[-1].split() == ["3"]


def test_collapse_rests_false_shows_all_bars():
    notes = [TabNote(0.0, 28, 0, 1), TabNote(8.0, 28, 0, 3)]
    out = to_text_tab(notes, bpm=120, max_width=1000, collapse_rests=False)
    assert "小節休み" not in out
    assert number_lines(out)[0].split() == ["1", "2", "3", "4", "5"]


@pytest.mark.parametrize("show_duration", [False, True])
def test_bars_covered_by_long_note_are_not_rests(show_duration):
    notes = [Assignment(Note(0.0, 6.0, 28), 4, 0), TabNote(12.0, 28, 0, 3)]  # 1〜3小節目は鳴っている
    out = to_text_tab(notes, bpm=120, max_width=1000, show_duration=show_duration)
    assert "(3小節休み)" in out  # 4〜6小節目
    assert number_lines(out)[0].split() == ["1", "2", "3"]


def test_bar_with_unplayable_note_is_not_rest():
    notes = [TabNote(0.0, 28, 0, 1), TabNote(8.0, 28, 0, 3)]
    out = to_text_tab(notes, unplayable=[Note(4.0, 0.1, 20)], bpm=120, max_width=1000)
    assert "小節休み" not in out  # 2小節目と4小節目は1小節ずつの空き


# --- 順番に弾く音が和音に見えないようにする ---


def _sequential(*starts):
    """開始時刻ごとに、E弦→A弦→D弦 と弦を変えた開放弦の音。"""
    return [TabNote(t, 28 + 5 * i, i, 0) for i, t in enumerate(starts)]


def test_later_note_in_same_column_moves_to_next_column():
    out = to_text_tab([TabNote(0.0, 31, 0, 3), TabNote(0.06, 35, 1, 2)], bpm=120, grid=16)
    assert _fret_cols(out, row=3) == [0]
    assert _fret_cols(out, row=2) == [1]
    assert "省いた音" not in out


# (0.06, 0.07) は単独で量子化すると別の列になる組み合わせ
@pytest.mark.parametrize("starts", [(0.0, 0.02), (1.0, 1.02), (0.06, 0.07)])
def test_notes_within_chord_tolerance_share_a_column(starts):
    out = to_text_tab(_sequential(*starts), bpm=120)
    assert _fret_cols(out, row=3) == _fret_cols(out, row=2)


def test_note_that_does_not_fit_is_omitted_without_moving_others():
    # 0.06秒の次の列には 0.125秒の音がある
    out = to_text_tab(_sequential(0.0, 0.06, 0.125), bpm=120)
    assert _fret_cols(out, row=3) == [0]
    assert _fret_cols(out, row=2) == []
    assert _fret_cols(out, row=1) == [1]
    assert "# 同じ列に収まらず省いた音（--grid や --bpm を確認してください）:\n#   小節 1（0.06秒）: A1\n" in out


def test_third_note_in_same_column_is_omitted():
    out = to_text_tab(_sequential(0.0, 0.03, 0.06), bpm=120)
    assert _fret_cols(out, row=2) == [1]
    assert "小節 1（0.06秒）: D2" in out


@pytest.mark.parametrize("show_duration", [False, True])
def test_shift_across_bar_line_adds_bar_and_matches_bar_numbers(show_duration):
    starts = [1.85, 1.91]  # どちらも 4/4 の1小節目の最後の列に丸まる
    out = to_text_tab(_sequential(*starts), bpm=120, max_width=200, show_duration=show_duration)
    assert number_lines(out)[0].split() == ["1", "2"]
    assert _fret_cols(out, row=3) == [15]
    assert _fret_cols(out, row=2) == [16]
    assert note_bar_numbers(starts, 120) == [1, 2]
    assert note_bar_numbers([1.91], 120, all_starts=starts) == [2]


def test_collapsed_rests_use_shifted_column():
    # 2音目は、ずらした先の小節に表示される
    out = to_text_tab(_sequential(5.85, 5.91), bpm=120, max_width=200)
    assert out.splitlines()[1] == "(2小節休み)"
    assert number_lines(out)[-1].split() == ["3", "4"]


def test_duration_starts_from_shifted_column():
    notes = [_long(0.0, 0.1, 0, 1), _long(0.06, 0.375, 1, 3, 33)]
    row = rows(to_text_tab(notes, bpm=120, show_duration=True))[2]
    assert row.startswith("A|.-3=====")


def test_column_shift_does_not_change_midi():
    from bass_tab.export import to_midi_bytes

    notes = [Note(0.0, 0.1, 31), Note(0.06, 0.1, 35)]
    div, _, got = _read_smf(to_midi_bytes(notes, 120.0))
    assert [on for on, _, _ in got] == [0, round(0.06 * 2 * div)]


# --- 末尾の一覧の小節番号（TAB 本体と同じ基準） ---


def _listed_bars(text):
    """末尾の一覧から (小節番号, 音名) を順に返す。"""
    found = re.findall(r"^#   小節 (-?\d+)（[\d.]+秒）: (\S+)$", text, re.M)
    return [(int(bar), name) for bar, name in found]


@pytest.mark.parametrize(
    "starts, kwargs",
    [
        # 検出ビートあり（間隔 0.6 秒で bpm=120 とずれている）
        ([0.5, 5.4, 10.3], dict(offset=0.5, beat_times=[0.5 + 0.6 * i for i in range(40)])),
        # beat_origin が 0 以外
        ([1.0, 3.0, 7.0], dict(offset=1.0, beat_times=[0.5 * i for i in range(40)], beat_origin=2)),
        # --trim
        ([4.0, 6.0, 10.0], dict(trim_bars=2)),
        # 最初の拍より前の音あり
        ([0.5, 2.1, 6.1], dict(offset=2.0, beat_times=[2.0 + 0.5 * i for i in range(40)])),
        # 最初の拍より前の音あり + --trim
        ([3.5, 8.1, 12.1], dict(offset=4.0, trim_bars=1)),
    ],
)
def test_listed_bar_numbers_match_tab_body(starts, kwargs):
    # 各時刻に、置ける音（A弦）と割当不可の音を1つずつ置く
    notes = [Assignment(Note(s, 0.1, 40), 3, k + 1) for k, s in enumerate(starts)]
    unplayable = [Note(s, 0.1, 20) for s in starts]
    out = to_text_tab(notes, unplayable, bpm=120, max_width=1000, collapse_rests=False, **kwargs)
    expected = [_bar_of_fret(out, k + 1) for k in range(len(starts))]
    assert None not in expected and len(set(expected)) > 1
    assert _listed_bars(out) == [(bar, "G#0") for bar in expected]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(offset=8.0),
        dict(trim_bars=1),
        dict(offset=4.0, beat_times=[4.0 + 0.5 * i for i in range(20)]),
    ],
)
def test_omitted_note_bar_number_matches_tab_body(kwargs):
    # 同じ弦で和音扱いの2音 → 後の音は省かれ、残した音と同じ小節になる
    notes = [Assignment(Note(s, 0.1, 40 + k), 3, k + 1) for k, s in enumerate((4.0, 6.0, 6.01))]
    out = to_text_tab(notes, bpm=120, max_width=1000, collapse_rests=False, **kwargs)
    assert _listed_bars(out) == [(_bar_of_fret(out, 2), "F#2")]


def test_omitted_by_column_collision_bar_number_with_trim():
    out = to_text_tab(_sequential(4.0, 4.06, 4.125), bpm=120, trim_bars=2)
    assert _listed_bars(out) == [(1, "A1")]


@pytest.mark.parametrize("kwargs", [dict(offset=4.0), dict(trim_bars=2)])
def test_unplayable_before_first_bar_is_bar_1(kwargs):
    out = to_text_tab([TabNote(4.0, 28, 0, 1)], [Note(0.0, 0.1, 20)], bpm=120, **kwargs)
    assert _listed_bars(out) == [(1, "G#0")]


def test_no_list_without_dropped_notes():
    out = to_text_tab([TabNote(0.0, 28, 0, 1)])
    assert "割当不可" not in out and "省いた音" not in out and "小節 " not in out
