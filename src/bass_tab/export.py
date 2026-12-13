"""TAB出力（テキストTAB）。

量子化の方針（後の .gp 出力でも同じ方針を使うこと）:
- 1列 = 16分音符。1拍（4分音符）= 4列
- 音の開始時刻（秒）を BPM から 16分音符単位に四捨五入して列に対応させる
- 音の長さは TAB には表現しない（開始位置のみ）
"""

from __future__ import annotations

from dataclasses import dataclass

# 弦番号: 0 = 最低弦（E）。標準4弦ベース
STRING_NAMES = ["E", "A", "D", "G"]
STEPS_PER_QUARTER = 4


@dataclass(frozen=True)
class TabNote:
    """弦・フレット割当済みのノート。string / fret が None なら割当不可。"""

    start: float  # 開始時刻（秒）
    pitch: int  # MIDIノート番号
    string: int | None = None
    fret: int | None = None


def _validate(bpm: float, beats_per_bar: int, beat_unit: int, max_width: int) -> None:
    if bpm <= 0:
        raise ValueError("bpm は正の数にしてください")
    if beats_per_bar <= 0 or beat_unit <= 0 or 16 % beat_unit != 0:
        raise ValueError("拍子が不正です（分母は 1,2,4,8,16）")
    if max_width <= 0:
        raise ValueError("max_width は正の整数にしてください")


def to_text_tab(
    notes: list[TabNote],
    bpm: float = 120.0,
    beats_per_bar: int = 4,
    beat_unit: int = 4,
    max_width: int = 80,
    string_names: list[str] | None = None,
) -> str:
    """ノート列を ASCII TAB（高い弦から順）に変換する。"""
    _validate(bpm, beats_per_bar, beat_unit, max_width)
    names = string_names or STRING_NAMES
    step_sec = 60.0 / bpm / STEPS_PER_QUARTER
    steps_per_bar = beats_per_bar * 16 // beat_unit

    placed: list[tuple[int, TabNote]] = []
    skipped: list[TabNote] = []
    for n in notes:
        if n.string is None or n.fret is None or not 0 <= n.string < len(names) or n.fret < 0:
            skipped.append(n)
        else:
            placed.append((max(0, round(n.start / step_sec)), n))

    total_steps = max((s for s, _ in placed), default=0) + 1
    n_bars = (total_steps + steps_per_bar - 1) // steps_per_bar
    digits = max((len(str(n.fret)) for _, n in placed), default=1)
    cell = digits + 1  # 隣接する音が連結して読めないよう1文字の余白を持つ

    # bars[bar][string] = 文字列
    grid = [[["-" * cell] * steps_per_bar for _ in names] for _ in range(n_bars)]
    for step, n in placed:
        bar, col = divmod(step, steps_per_bar)
        grid[bar][n.string][col] = str(n.fret).ljust(cell, "-")  # type: ignore[index]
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
        for s in reversed(range(len(names))):
            out.append(names[s].ljust(prefix - 1) + "|" + "".join(bar_texts[b][s] for b in group))
        out.append("")

    if skipped:
        out.append("# 割当不可の音:")
        for n in sorted(skipped, key=lambda x: x.start):
            out.append(f"#   {n.start:.2f}秒 MIDI {n.pitch}")
    return "\n".join(out).rstrip("\n") + "\n"
