"""WAV → ベース分離 → 音程検出 → 弦・フレット割り当て → TAB出力。"""

__version__ = "0.0.1"

# 標準の4弦ベース（MIDIノート番号）：E1 A1 D2 G2
STANDARD_TUNING = (28, 33, 38, 43)
MAX_FRET = 24
