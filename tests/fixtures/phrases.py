"""運指の回帰テスト用に自作したベースフレーズ（MIDI番号のノート列）。著作物は含まない。"""

from __future__ import annotations

from bass_tab.models import Note


def _seq(midis: list[int], step: float = 0.5) -> list[Note]:
    return [Note(i * step, step * 0.9, m) for i, m in enumerate(midis)]


def scale() -> list[Note]:
    """Aマイナーペンタトニックの上昇・下降。"""
    up = [33, 36, 38, 40, 43, 45]
    return _seq(up + up[-2::-1])


def root_notes() -> list[Note]:
    """ルート弾き（Am - F - C - G）。"""
    return _seq([33] * 4 + [29] * 4 + [36] * 4 + [31] * 4)


def octave_jumps() -> list[Note]:
    """オクターブ跳躍。"""
    return _seq([28, 40, 28, 40, 33, 45, 33, 45, 38, 50, 38, 50])


def high_register() -> list[Note]:
    """高音域（12フレットより上）。"""
    return _seq([55, 57, 59, 60, 62, 60, 59, 57, 55, 62, 64, 62])


PHRASES = {
    "scale": scale,
    "root_notes": root_notes,
    "octave_jumps": octave_jumps,
    "high_register": high_register,
}
