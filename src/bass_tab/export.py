"""TAB出力（テキストTAB / Guitar Pro）。

量子化の方針（後の .gp 出力でも同じ方針を使うこと）:
- 1列 = 16分音符。1拍（4分音符）= 4列
- 音の開始時刻（秒）を BPM から 16分音符単位に四捨五入して列に対応させる
- 音の長さは TAB には表現しない（開始位置のみ）
"""

from __future__ import annotations

from pathlib import Path

from bass_tab.models import (
    DEFAULT_MAX_FRET,
    STANDARD_STRING_NAMES,
    STANDARD_TUNING,
    Assignment,
    Note,
)

# 弦番号は models.py の規約（1 = 最も高い弦）。弦名は高い弦から並べる
STRING_NAMES = list(reversed(STANDARD_STRING_NAMES))
STEPS_PER_QUARTER = 4


def _validate(bpm: float, beats_per_bar: int, beat_unit: int, max_width: int) -> None:
    if bpm <= 0:
        raise ValueError("bpm は正の数にしてください")
    if beats_per_bar <= 0 or beat_unit <= 0 or 16 % beat_unit != 0:
        raise ValueError("拍子が不正です（分母は 1,2,4,8,16）")
    if max_width <= 0:
        raise ValueError("max_width は正の整数にしてください")


class MissingDependencyError(RuntimeError):
    """任意依存のパッケージが入っていないとき。"""


def _quantize(
    assignments: list[Assignment], bpm: float, n_strings: int
) -> tuple[list[tuple[int, Assignment]], list[Note]]:
    """(列番号, 割り当て) の列と、置けなかった音を返す。テキストTABと .gp で共通。"""
    step_sec = 60.0 / bpm / STEPS_PER_QUARTER
    placed: list[tuple[int, Assignment]] = []
    skipped: list[Note] = []
    for a in assignments:
        if not 1 <= a.string <= n_strings or a.fret < 0:
            skipped.append(a.note)
        else:
            placed.append((max(0, round(a.note.start / step_sec)), a))
    return placed, skipped


def to_text_tab(
    assignments: list[Assignment],
    unplayable: list[Note] | None = None,
    bpm: float = 120.0,
    beats_per_bar: int = 4,
    beat_unit: int = 4,
    max_width: int = 80,
    string_names: list[str] | None = None,
) -> str:
    """割り当て結果を ASCII TAB（高い弦から順）に変換する。

    ``assignments`` / ``unplayable`` は ``assign_fingering`` の結果をそのまま渡せる。
    ``string_names`` は高い弦から順（string=1 が先頭）。
    """
    _validate(bpm, beats_per_bar, beat_unit, max_width)
    names = string_names or STRING_NAMES
    steps_per_bar = beats_per_bar * 16 // beat_unit

    placed, skipped = _quantize(assignments, bpm, len(names))
    skipped = list(unplayable or []) + skipped

    total_steps = max((s for s, _ in placed), default=0) + 1
    n_bars = (total_steps + steps_per_bar - 1) // steps_per_bar
    digits = max((len(str(a.fret)) for _, a in placed), default=1)
    cell = digits + 1  # 隣接する音が連結して読めないよう1文字の余白を持つ

    # bars[bar][string] = 文字列
    grid = [[["-" * cell] * steps_per_bar for _ in names] for _ in range(n_bars)]
    for step, a in placed:
        bar, col = divmod(step, steps_per_bar)
        grid[bar][a.string - 1][col] = str(a.fret).ljust(cell, "-")
    bar_texts = [["".join(row) + "|" for row in bar] for bar in grid]

    # 小節単位で折り返し（先頭の "X|" 分の幅を含める）
    prefix = max(len(s) for s in names) + 1
    lines_of_bars: list[list[int]] = []
    cur: list[int] = []
    width = prefix
    for i, bt in enumerate(bar_texts):
        w = len(bt[0])
        if cur and width + w > max_width:
            lines_of_bars.append(cur)
            cur, width = [], prefix
        cur.append(i)
        width += w
    lines_of_bars.append(cur)

    out: list[str] = []
    for group in lines_of_bars:
        for s in range(len(names)):
            out.append(names[s].ljust(prefix - 1) + "|" + "".join(bar_texts[b][s] for b in group))
        out.append("")

    if skipped:
        out.append("# 割当不可の音:")
        for n in sorted(skipped, key=lambda x: x.start):
            out.append(f"#   {n.start:.2f}秒 MIDI {n.midi}")
    return "\n".join(out).rstrip("\n") + "\n"


def _gp_layout(
    assignments: list[Assignment], bpm: float, steps_per_bar: int, n_strings: int
) -> tuple[dict[int, dict[int, int]], int]:
    """(列 -> {弦: フレット}, 小節数)。テキストTABと同じ ``_quantize`` を使う。"""
    placed, _ = _quantize(assignments, bpm, n_strings)
    total_steps = max((s for s, _ in placed), default=0) + 1
    n_bars = (total_steps + steps_per_bar - 1) // steps_per_bar
    by_step: dict[int, dict[int, int]] = {}
    for step, a in placed:
        # 同じ列・同じ弦に複数の音が来た場合は最初の1音だけ残す
        by_step.setdefault(step, {}).setdefault(a.string, a.fret)
    return by_step, n_bars


def to_gp(
    assignments: list[Assignment],
    bpm: float,
    path: str | Path,
    beats_per_bar: int = 4,
    beat_unit: int = 4,
) -> None:
    """割り当て結果を Guitar Pro 形式（GP5 のバイナリ）で ``path`` に書く。

    4弦ベース（E1 A1 D2 G2）の1トラック。テキストTABと同じ量子化（1列 = 16分音符）で、
    全ての列に16分音符の拍（音がない列は休符）を置く。割当不可の音は含めない。
    音の長さは全て16分音符固定。テンポ（song.tempo と各小節）は ``round(bpm)`` に丸める
    （GP のテンポは整数）。列の量子化には丸め前の ``bpm`` を使う。
    同じ列・同じ弦に複数の音があるときは最初の1音だけを残す。
    PyGuitarPro 未インストール時は ``MissingDependencyError``。
    """
    _validate(bpm, beats_per_bar, beat_unit, 1)
    try:
        import guitarpro as gp
    except ImportError as e:
        raise MissingDependencyError(
            "Guitar Pro 形式の出力には PyGuitarPro が必要です。"
            " `pip install PyGuitarPro`（または `pip install .[ml]`）で入れてください"
        ) from e

    n_strings = len(STANDARD_TUNING)
    steps_per_bar = beats_per_bar * 16 // beat_unit
    step_ticks = gp.Duration.quarterTime // STEPS_PER_QUARTER
    by_step, n_bars = _gp_layout(assignments, bpm, steps_per_bar, n_strings)

    song = gp.Song()
    song.tempo = round(bpm)
    track = song.tracks[0]
    track.name = "Bass"
    track.fretCount = DEFAULT_MAX_FRET
    # 弦番号は 1 = 最も高い弦。STANDARD_TUNING は低い弦から
    track.strings = [
        gp.GuitarString(i + 1, pitch) for i, pitch in enumerate(reversed(STANDARD_TUNING))
    ]
    song.measureHeaders = []
    track.measures = []
    for bar in range(n_bars):
        header = gp.MeasureHeader()
        header.number = bar + 1
        header.start = bar * steps_per_bar * step_ticks
        header.timeSignature.numerator = beats_per_bar
        header.timeSignature.denominator.value = beat_unit
        header.tempo.value = round(bpm)
        song.measureHeaders.append(header)
        measure = gp.Measure(track, header)
        track.measures.append(measure)
        voice = measure.voices[0]
        voice.beats = []
        for col in range(steps_per_bar):
            step = bar * steps_per_bar + col
            beat = gp.Beat(voice)
            beat.start = header.start + col * step_ticks
            beat.duration = gp.Duration(value=16)
            frets = by_step.get(step)
            if frets:
                beat.status = gp.BeatStatus.normal
                for string, fret in sorted(frets.items()):
                    beat.notes.append(gp.Note(beat, value=fret, string=string))
            else:
                beat.status = gp.BeatStatus.rest
            voice.beats.append(beat)
    gp.write(song, str(path), version=(5, 1, 0))
