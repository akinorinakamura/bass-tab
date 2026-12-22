"""テキストTABの各段の時刻表示（--timestamps）のテスト。"""

import re

import pytest

from bass_tab import cli
from bass_tab.export import to_text_tab
from bass_tab.models import Assignment, Note

TIME_LINE = re.compile(r"^ +\d+:\d{2}$")
WIDTH_2_BARS = 70  # 4/4・grid16 の小節（33桁）が1段に2つ並ぶ幅


def _assignments(starts):
    return [Assignment(Note(start=s, duration=0.5, midi=28), string=4, fret=0) for s in starts]


def _times(text):
    return [line.strip() for line in text.splitlines() if TIME_LINE.match(line)]


def test_each_row_shows_first_bar_time():
    text = to_text_tab(_assignments([0, 2, 4, 6, 8, 10]), bpm=120, max_width=WIDTH_2_BARS, timestamps=True)

    assert _times(text) == ["0:00", "0:04", "0:08"]
    lines = text.splitlines()
    first = lines.index("  0:00")
    assert lines[first + 1].split() == ["1", "2"]


def test_default_output_is_unchanged():
    args = _assignments([0, 4, 8])
    with_times = to_text_tab(args, bpm=120, max_width=WIDTH_2_BARS, timestamps=True)
    without = to_text_tab(args, bpm=120, max_width=WIDTH_2_BARS)

    assert _times(without) == []
    assert [line for line in with_times.splitlines() if not TIME_LINE.match(line)] == without.splitlines()


def test_times_follow_beat_list():
    # 前半は1拍0.5秒、後半は1拍1秒
    beats = [0.5 * i for i in range(9)] + [4.0 + i for i in range(1, 16)]
    text = to_text_tab(
        _assignments([0, 4, 12]), bpm=120, beat_times=beats, max_width=40, timestamps=True, collapse_rests=False
    )

    assert _times(text) == ["0:00", "0:02", "0:04", "0:08", "0:12"]


def test_times_beyond_last_beat_and_with_beat_origin():
    beats = [1.0 + 0.5 * i for i in range(6)]
    text = to_text_tab(
        _assignments([2.0, 6.0]), bpm=120, beat_times=beats, beat_origin=2, max_width=40, timestamps=True
    )

    assert _times(text) == ["0:02", "0:04", "0:06"]


def test_time_origin_is_added():
    text = to_text_tab(_assignments([0, 4]), bpm=120, max_width=WIDTH_2_BARS, timestamps=True, time_origin=60.0)

    assert _times(text) == ["1:00", "1:04"]


def test_trimmed_bars_keep_source_time():
    text = to_text_tab(_assignments([8, 10]), bpm=120, max_width=WIDTH_2_BARS, trim_bars=4, timestamps=True)

    assert _times(text) == ["0:08"]


def test_note_before_first_beat_shifts_times_back():
    # offset=4 より前の音で小節が足されても、時刻は音源上のまま
    text = to_text_tab(_assignments([2, 4]), bpm=120, offset=4.0, max_width=40, timestamps=True)

    assert _times(text) == ["0:02", "0:04"]


@pytest.mark.parametrize("width", [20, 40, 80])
def test_time_lines_fit_width(width):
    text = to_text_tab(_assignments([0, 4, 600]), bpm=120, max_width=width, timestamps=True, time_origin=3600.0)

    assert _times(text)
    assert all(len(line) <= width for line in text.splitlines() if TIME_LINE.match(line))


@pytest.mark.parametrize("extra, expected", [([], []), (["--timestamps"], ["0:00", "0:02", "0:04"])])
def test_cli_from_notes(tmp_path, capsys, extra, expected):
    notes = tmp_path / "notes.csv"
    notes.write_text("start,end,midi\n0.0,0.5,28\n4.0,4.5,28\n", encoding="utf-8")

    code = cli.main(["--from-notes", str(notes), "--bpm", "120", "--width", "40", *extra])

    assert code == 0
    assert _times(capsys.readouterr().out) == expected


def test_cli_start_is_passed_to_config():
    args = cli.build_parser().parse_args(["in.wav", "--start", "60", "--timestamps"])
    config = cli._build_config(args)

    assert config.timestamps is True
    assert config.start_sec == 60.0
