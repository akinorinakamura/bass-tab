"""各段階で共有するデータ型と定数。

弦番号の規約（Guitar Pro 形式と同じ）:
    1 = 最も高い弦。標準4弦ベースなら G=1, D=2, A=3, E=4。
フレット: 0 = 開放弦。
チューニングは「低い弦から高い弦の順（昇順）」の開放弦 MIDI 番号。
"""

from __future__ import annotations

from dataclasses import dataclass, field

# 標準の4弦ベース（低い弦から）：E1 A1 D2 G2
STANDARD_TUNING: tuple[int, ...] = (28, 33, 38, 43)
# STANDARD_TUNING と同じ順（低い弦から）の弦名
STANDARD_STRING_NAMES: tuple[str, ...] = ("E", "A", "D", "G")
DEFAULT_MAX_FRET = 24

# プリセット（低い弦から）。CLI の --strings / --tuning で使う
FIVE_STRING_TUNING: tuple[int, ...] = (23, 28, 33, 38, 43)  # B0 E1 A1 D2 G2
DROP_D_TUNING: tuple[int, ...] = (26, 33, 38, 43)  # D1 A1 D2 G2
STRING_COUNT_PRESETS: dict[int, tuple[int, ...]] = {4: STANDARD_TUNING, 5: FIVE_STRING_TUNING}
TUNING_PRESETS: dict[str, tuple[int, ...]] = {
    "standard": STANDARD_TUNING,
    "5string": FIVE_STRING_TUNING,
    "drop-d": DROP_D_TUNING,
}

_NOTE_OFFSETS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_PITCH_CLASS_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
MAX_STRINGS = 8


def note_name_to_midi(name: str) -> int:
    """音名（例: "E1", "F#2", "Bb1"）を MIDI 番号にする。C-1 = 0、E1 = 28。不正なら ValueError。"""
    text = name.strip()
    if len(text) < 2 or text[0].upper() not in _NOTE_OFFSETS:
        raise ValueError(f"音名を解釈できません: {name!r}")
    pitch = _NOTE_OFFSETS[text[0].upper()]
    rest = text[1:]
    if rest[0] in "#b":
        pitch += 1 if rest[0] == "#" else -1
        rest = rest[1:]
    digits = rest[1:] if rest.startswith("-") else rest
    if not digits.isascii() or not digits.isdigit():
        raise ValueError(f"音名を解釈できません: {name!r}")
    midi = pitch + (int(rest) + 1) * 12
    if not 0 <= midi <= 127:
        raise ValueError(f"音名の範囲外です: {name!r}")
    return midi


def parse_tuning(text: str) -> tuple[int, ...]:
    """"B0,E1,A1,D2,G2" のような音名のカンマ区切りを、昇順の MIDI 番号タプルにする（純粋関数）。

    プリセット名（standard / 5string / drop-d）も受け付ける。
    不正な音名・空・降順や重複・弦数の多すぎる指定は ValueError。
    """
    key = text.strip().lower()
    if key in TUNING_PRESETS:
        return TUNING_PRESETS[key]
    parts = text.split(",")
    if any(not p.strip() for p in parts):
        raise ValueError(f"チューニングの指定が空です: {text!r}")
    tuning = tuple(note_name_to_midi(p) for p in parts)
    if len(tuning) > MAX_STRINGS:
        raise ValueError(f"弦は {MAX_STRINGS} 本までです: {text!r}")
    if any(b <= a for a, b in zip(tuning, tuning[1:])):
        raise ValueError(f"低い弦から高い弦の昇順で指定してください: {text!r}")
    return tuning


def string_names_for(tuning: tuple[int, ...]) -> list[str]:
    """チューニング（低い弦から）の弦名を、高い弦から順（string=1 が先頭）で返す。"""
    return [_PITCH_CLASS_NAMES[m % 12] for m in reversed(tuning)]


def midi_to_note_name(midi: int) -> str:
    """MIDI 番号を音名にする（C-1 = 0、E1 = 28。note_name_to_midi の逆。変化記号は # を使う）。"""
    return f"{_PITCH_CLASS_NAMES[midi % 12]}{midi // 12 - 1}"


@dataclass(frozen=True)
class Note:
    start: float  # 開始時刻（秒）
    duration: float  # 長さ（秒）
    midi: int  # MIDI ノート番号
    # 音の確からしさ（0〜1）。検出方式が出さないときは None。ノートの同一性には使わない
    confidence: float | None = field(default=None, compare=False)
    # 音量（同じ曲の中で比べる相対値。尺度は検出方式による）。分からないときは None。ノートの同一性には使わない
    velocity: float | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Assignment:
    note: Note
    string: int  # 1 = 最も高い弦
    fret: int  # 0 = 開放弦
