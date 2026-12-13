"""TAB出力（テキストTAB）。

量子化の方針（後の .gp 出力でも同じ方針を使うこと）:
- 1列 = 16分音符。1拍（4分音符）= 4列
- 音の開始時刻（秒）を BPM から 16分音符単位に四捨五入して列に対応させる
- 音の長さは TAB には表現しない（開始位置のみ）
"""

from __future__ import annotations

from bass_tab.models import STANDARD_STRING_NAMES, Assignment, Note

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
    step_sec = 60.0 / bpm / STEPS_PER_QUARTER
    steps_per_bar = beats_per_bar * 16 // beat_unit

    placed: list[tuple[int, Assignment]] = []
    skipped: list[Note] = list(unplayable or [])
    for a in assignments:
        if not 1 <= a.string <= len(names) or a.fret < 0:
            skipped.append(a.note)
        else:
            placed.append((max(0, round(a.note.start / step_sec)), a))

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
