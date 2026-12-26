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


def repeated_root() -> list[Note]:
    """同じ音の連打（8分のルート弾き、音が変わる前後も含む）。"""
    return _seq([40] * 8 + [43] * 4 + [45] * 4 + [40] * 4, 0.25)


def octave_shuttle() -> list[Note]:
    """ルートとオクターブの往復（ディスコ風）。"""
    return _seq([33, 45] * 4 + [31, 43] * 4 + [36, 48] * 4)


def walking_bass() -> list[Note]:
    """ウォーキングベース（Cのブルース進行の抜粋）。"""
    return _seq([36, 40, 43, 45, 46, 45, 43, 40, 41, 45, 48, 50, 43, 47, 50, 53])


def fifth_leaps() -> list[Note]:
    """ルートと5度の跳躍（上下）。"""
    return _seq([28, 35, 28, 35, 33, 40, 33, 40, 38, 45, 38, 45])


# 運指テスト用（同音連打・跳躍の性質を検証する）
FINGERING_PHRASES = {
    "repeated_root": repeated_root,
    "octave_shuttle": octave_shuttle,
    "walking_bass": walking_bass,
    "fifth_leaps": fifth_leaps,
    "octave_jumps": octave_jumps,
    "root_notes": root_notes,
}


def db_major_scale() -> list[Note]:
    """D♭メジャースケール（開放弦を使わず、1つのポジションで弾ける）。"""
    return _seq([37, 39, 41, 42, 44, 46, 48, 49])


def db_major_scale_up_down() -> list[Note]:
    """D♭メジャースケールの上昇・下降。"""
    up = [37, 39, 41, 42, 44, 46, 48, 49]
    return _seq(up + up[-2::-1])


def b_major_arpeggio() -> list[Note]:
    """Bメジャーのアルペジオ（開放弦を使わないポジション固定の音型）。"""
    return _seq([35, 39, 42, 47, 42, 39, 35])


# 左手の位置を固定して弾けるフレーズ
POSITION_PHRASES = {
    "db_major_scale": db_major_scale,
    "db_major_scale_up_down": db_major_scale_up_down,
    "b_major_arpeggio": b_major_arpeggio,
}


PHRASES = {
    "scale": scale,
    "root_notes": root_notes,
    "octave_jumps": octave_jumps,
    "high_register": high_register,
}
