"""ノートの重なりの整理（--mono）。後から始まるノートの開始で、前のノートを切る。"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

from .models import Note

_EPS = 1e-9


def trim_overlaps(notes: Iterable[Note]) -> tuple[list[Note], int]:
    """重なるノートの前側を、次に始まるノートの開始で切る（純粋関数）。``(ノート列, 切った数)`` を返す。

    - 重ならないノートは変えない（端点が接するだけも重ならない）。
    - 同じ開始時刻のノート（和音）は互いに切らない。次の開始時刻より後ろへ伸びる分だけ切る。
    - 開始時刻・音程・信頼度は保つ。結果は start 昇順（同時刻は音程順）。
    """
    ordered = sorted(notes, key=lambda n: (n.start, n.midi))
    starts = sorted({n.start for n in ordered})
    next_start: dict[float, float] = dict(zip(starts, starts[1:]))  # 開始時刻 -> 次に大きい開始時刻
    result: list[Note] = []
    trimmed = 0
    for n in ordered:
        nxt = next_start.get(n.start)
        if nxt is not None and n.start + n.duration > nxt + _EPS:
            result.append(replace(n, duration=nxt - n.start))
            trimmed += 1
        else:
            result.append(n)
    return result, trimmed
