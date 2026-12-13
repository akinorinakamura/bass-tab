"""各段階で共有するデータ型と定数。

弦番号の規約（Guitar Pro 形式と同じ）:
    1 = 最も高い弦。標準4弦ベースなら G=1, D=2, A=3, E=4。
フレット: 0 = 開放弦。
チューニングは「低い弦から高い弦の順（昇順）」の開放弦 MIDI 番号。
"""

from __future__ import annotations

from dataclasses import dataclass

# 標準の4弦ベース（低い弦から）：E1 A1 D2 G2
STANDARD_TUNING: tuple[int, ...] = (28, 33, 38, 43)
# STANDARD_TUNING と同じ順（低い弦から）の弦名
STANDARD_STRING_NAMES: tuple[str, ...] = ("E", "A", "D", "G")
DEFAULT_MAX_FRET = 24


@dataclass(frozen=True)
class Note:
    start: float  # 開始時刻（秒）
    duration: float  # 長さ（秒）
    midi: int  # MIDI ノート番号


@dataclass(frozen=True)
class Assignment:
    note: Note
    string: int  # 1 = 最も高い弦
    fret: int  # 0 = 開放弦
