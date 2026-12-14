"""TAB出力（テキストTAB）。

量子化の方針（後の .gp 出力でも同じ方針を使うこと）:
- 1列 = 16分音符。1拍（4分音符）= 4列
- 音の開始時刻（秒）を、最初のビート時刻（offset）を起点に BPM から 16分音符単位に四捨五入して
  列に対応させる。ビート列（beat_times）があるときは、ビート間を線形に補間して位置を求める
  （BPM の誤差や揺れで、曲が進むほどずれるのを防ぐ）
- 音の長さは TAB には表現しない（開始位置のみ）
"""

from __future__ import annotations

import bisect
import math

from bass_tab.models import STANDARD_STRING_NAMES, STANDARD_TUNING, Assignment, Note, midi_to_note_name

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


def _beat_position(t: float, beats: list[float], bpm: float) -> float:
    """時刻 t（秒）を、最初のビートを 0 とする拍位置（4分音符単位）に変換する。"""
    if t >= beats[-1] or len(beats) == 1:
        last_interval = (beats[-1] - beats[-2]) if len(beats) > 1 else 60.0 / bpm
        return (len(beats) - 1) + (t - beats[-1]) / last_interval
    if t < beats[0]:
        return (t - beats[0]) * bpm / 60.0
    i = bisect.bisect_right(beats, t) - 1
    return i + (t - beats[i]) / (beats[i + 1] - beats[i])


def format_header(
    bpm: float,
    beats_per_bar: int = 4,
    beat_unit: int = 4,
    tuning: tuple[int, ...] | None = None,
    bpm_auto: bool = False,
) -> str:
    """TAB の先頭に付ける1行のコメント（純粋関数）。調弦は低い弦から順に固定。

    ``bpm_auto`` が True のときだけ、自動検出の注記を添える。
    """
    names = " ".join(midi_to_note_name(m) for m in (tuning if tuning is not None else STANDARD_TUNING))
    line = f"# BPM: {bpm:g} / 拍子: {beats_per_bar}/{beat_unit} / 調弦: {names}"
    if bpm_auto:
        line += "（自動検出。倍・半分に見える場合は --bpm で指定）"
    return line


def to_text_tab(
    assignments: list[Assignment],
    unplayable: list[Note] | None = None,
    bpm: float = 120.0,
    beats_per_bar: int = 4,
    beat_unit: int = 4,
    max_width: int = 80,
    string_names: list[str] | None = None,
    offset: float = 0.0,
    beat_times: list[float] | None = None,
    tuning: tuple[int, ...] | None = None,
    bpm_auto: bool = False,
) -> str:
    """割り当て結果を ASCII TAB（高い弦から順）に変換する。先頭に「#」のヘッダ行（BPM・拍子・調弦）を付ける。

    ``tuning`` は低い弦から順の開放弦 MIDI 番号（ヘッダ表示用。省略時は標準4弦）。
    ``bpm_auto`` は BPM を自動検出したかどうか（ヘッダの注記に使う）。

    ``assignments`` / ``unplayable`` は ``assign_fingering`` の結果をそのまま渡せる。
    ``string_names`` は高い弦から順（string=1 が先頭）。
    ``offset`` は最初のビート時刻（秒）。``beat_times`` は検出したビート時刻（秒、昇順）で、
    あれば ``offset`` の代わりにこれを基準に量子化する。
    """
    _validate(bpm, beats_per_bar, beat_unit, max_width)
    if not math.isfinite(offset) or offset < 0:
        offset = 0.0
    beats = list(beat_times or [])
    if any(not math.isfinite(b) for b in beats) or any(b <= a for a, b in zip(beats, beats[1:])):
        beats = []
    names = string_names or STRING_NAMES
    step_sec = 60.0 / bpm / STEPS_PER_QUARTER
    steps_per_bar = beats_per_bar * 16 // beat_unit

    placed: list[tuple[int, Assignment]] = []
    skipped: list[Note] = list(unplayable or [])
    for a in assignments:
        if not 1 <= a.string <= len(names) or a.fret < 0:
            skipped.append(a.note)
        else:
            if beats:
                pos = _beat_position(a.note.start, beats, bpm) * STEPS_PER_QUARTER
            else:
                pos = (a.note.start - offset) / step_sec
            placed.append((round(pos), a))

    # 最初のビートより前の音（負の位置）は、潰さずに小節単位で全体をずらして先頭に小節を足す
    # （小節内の拍位置を保つため、ずらす量は小節の整数倍にする）
    min_step = min((s for s, _ in placed), default=0)
    if min_step < 0:
        shift = -(min_step // steps_per_bar) * steps_per_bar
        placed = [(s + shift, a) for s, a in placed]

    # 同じ(弦, 位置)に量子化された音は先の1音だけ残し、残りは黙って消さず割当不可欄に回す
    occupied: set[tuple[int, int]] = set()
    kept: list[tuple[int, Assignment]] = []
    for s, a in placed:
        if (a.string, s) in occupied:
            skipped.append(a.note)
        else:
            occupied.add((a.string, s))
            kept.append((s, a))
    placed = kept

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

    out: list[str] = [format_header(bpm, beats_per_bar, beat_unit, tuning, bpm_auto)]
    for group in lines_of_bars:
        # 小節番号行（1始まり）。各小節の先頭の列の上に置く。次の番号と重ならないよう小節幅に収める
        number_line = " " * prefix
        for b in group:
            w = len(bar_texts[b][0])
            number_line += str(b + 1)[: w - 1].ljust(w)
        out.append(number_line.rstrip())
        for s in range(len(names)):
            out.append(names[s].ljust(prefix - 1) + "|" + "".join(bar_texts[b][s] for b in group))
        out.append("")

    if skipped:
        out.append("# 割当不可の音:")
        for n in sorted(skipped, key=lambda x: x.start):
            out.append(f"#   {n.start:.2f}秒 MIDI {n.midi}")
    return "\n".join(out).rstrip("\n") + "\n"
