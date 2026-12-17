"""前後と1オクターブずれた孤立音の補正（純粋関数）。倍音の拾い間違いを直す。"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

from .models import DEFAULT_MAX_FRET, STANDARD_TUNING, Note

DEFAULT_MAX_GAP_SEC = 0.5  # 前後のノートとの隙間がこれ以内のときだけ「同じフレーズ」とみなす
NEIGHBOR_TOLERANCE = 2  # 前後の2音がこの半音数以内なら「近い」


def fix_isolated_octave_jumps(
    notes: Iterable[Note],
    max_gap_sec: float = DEFAULT_MAX_GAP_SEC,
    tuning: tuple[int, ...] = STANDARD_TUNING,
    max_fret: int = DEFAULT_MAX_FRET,
) -> tuple[list[Note], int]:
    """前後と1オクターブずれた孤立した1音を、前後に合わせて±12半音動かす。``(ノート列, 補正数)`` を返す。

    補正するのは、前後の隣接ノートが互いに近い音高（±2半音以内）で、
    その中央値との差がちょうど ±12 半音で、前後との隙間が ``max_gap_sec`` 以内の音だけ。
    連続した2音以上のずれ（前後が近くならない）や実際の跳躍フレーズには触らない。
    補正後に音域（``min(tuning)`` 〜 ``max(tuning) + max_fret``）の外になる場合も触らない。
    入力と同じ順序で返し、開始時刻・長さ・その他の属性は変えず、音高だけを変える。
    """
    items = list(notes)
    if not tuning:
        raise ValueError("tuning が空です")
    low, high = min(tuning), max(tuning) + max_fret
    order = sorted(range(len(items)), key=lambda i: (items[i].start, items[i].midi))
    result = list(items)
    count = 0
    for pos in range(1, len(order) - 1):
        prev, cur, nxt = (items[order[pos + d]] for d in (-1, 0, 1))
        if not prev.start < cur.start < nxt.start:
            continue  # 同時発音（和音）は対象外
        if cur.start - (prev.start + prev.duration) > max_gap_sec:
            continue
        if nxt.start - (cur.start + cur.duration) > max_gap_sec:
            continue
        if abs(prev.midi - nxt.midi) > NEIGHBOR_TOLERANCE:
            continue
        diff = cur.midi - (prev.midi + nxt.midi) / 2
        if abs(abs(diff) - 12) > 1:
            continue
        fixed = cur.midi - 12 if diff > 0 else cur.midi + 12
        if not low <= fixed <= high:
            continue
        result[order[pos]] = replace(cur, midi=fixed)
        count += 1
    return result, count
