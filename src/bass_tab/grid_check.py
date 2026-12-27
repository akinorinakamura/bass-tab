"""量子化の grid が曲のリズム（16分系・3連系）に合っているかを調べる（純粋関数）。"""
from __future__ import annotations

from collections.abc import Sequence

from .export import _beat_position, check_time_signature_grid

# 誤警告を避けるための保守的なしきい値。ずれは4分音符を 1 とした、最寄りの列との差の平均
MIN_NOTES_FOR_GRID_CHECK = 16  # これ未満なら判定しない
MIN_CURRENT_ERROR = 0.035  # 指定中の grid のずれがこれ未満なら、合っているとみなす
MAX_OTHER_ERROR = 0.03  # もう一方の grid のずれがこれを超えるなら勧めない
MAX_ERROR_RATIO = 0.5  # もう一方のずれが、指定中のずれのこの割合以下なら「明確に小さい」

ALTERNATIVE_GRIDS = {16: 12, 12: 16}  # 指定中の grid → 比べる grid（8 は判定しない）


def _mean_error(positions: Sequence[float], grid: int) -> float:
    steps = grid / 4  # 1拍（4分音符）の列数
    return sum(abs(p * steps - round(p * steps)) for p in positions) / steps / len(positions)


def suggest_grid(
    starts: Sequence[float],
    bpm: float,
    grid: int,
    offset: float = 0.0,
    beat_times: Sequence[float] = (),
    beats_per_bar: int = 4,
    beat_unit: int = 4,
) -> int | None:
    """ノート開始時刻（秒）から、指定中の grid より合いそうな grid を返す。なければ None。

    拍の位置は ``beat_times``（空なら ``offset`` と ``bpm``）を基準にする。
    拍の位置が信頼できるかは呼び出し側が判断する。拍子で使えない grid は勧めない。
    """
    other = ALTERNATIVE_GRIDS.get(grid)
    if other is None or bpm <= 0 or len(starts) < MIN_NOTES_FOR_GRID_CHECK:
        return None
    try:
        check_time_signature_grid(beats_per_bar, beat_unit, other)
    except ValueError:
        return None
    beats = list(beat_times)
    if beats:
        positions = [_beat_position(t, beats, bpm) for t in starts]
    else:
        positions = [(t - offset) * bpm / 60.0 for t in starts]
    current_error = _mean_error(positions, grid)
    other_error = _mean_error(positions, other)
    if (
        current_error >= MIN_CURRENT_ERROR
        and other_error <= MAX_OTHER_ERROR
        and other_error <= current_error * MAX_ERROR_RATIO
    ):
        return other
    return None
