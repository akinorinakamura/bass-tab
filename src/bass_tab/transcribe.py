"""音程検出（Basic Pitch のラッパー）。ベースのWAVからノート列を作る。"""
from __future__ import annotations

import importlib
import os
from collections.abc import Iterable

from .audio_input import DEFAULT_MAX_SIZE_BYTES, validate_audio_path
from .models import DEFAULT_MAX_FRET, STANDARD_TUNING, Note

# 経験的な既定値。後で調整できるよう filter_notes / transcribe の引数にしている
DEFAULT_MIN_MIDI = STANDARD_TUNING[0]  # E1 = 28
DEFAULT_MAX_MIDI = STANDARD_TUNING[-1] + DEFAULT_MAX_FRET  # G2 の24フレット = 67
DEFAULT_MIN_DURATION = 0.05  # 秒


class TranscriptionError(Exception):
    """音程検出に失敗した。"""


class BasicPitchNotInstalledError(TranscriptionError):
    """Basic Pitch が未導入。"""


def filter_notes(
    notes: Iterable[Note],
    min_midi: int = DEFAULT_MIN_MIDI,
    max_midi: int = DEFAULT_MAX_MIDI,
    min_duration: float = DEFAULT_MIN_DURATION,
) -> list[Note]:
    """音域外と短すぎるノートを除き、start 昇順（同時刻は音程順）で返す。

    同じ開始時刻のノート（和音）はそのまま残す。
    """
    kept = [n for n in notes if min_midi <= n.midi <= max_midi and n.duration >= min_duration]
    return sorted(kept, key=lambda n: (n.start, n.midi))


def transcribe(
    bass_wav: str | os.PathLike[str],
    min_midi: int = DEFAULT_MIN_MIDI,
    max_midi: int = DEFAULT_MAX_MIDI,
    min_duration: float = DEFAULT_MIN_DURATION,
    max_size_bytes: int = DEFAULT_MAX_SIZE_BYTES,
) -> list[Note]:
    """ベースのWAVから Note 列を取り出す。Basic Pitch は呼び出し時に初めて import する。"""
    src = validate_audio_path(bass_wav, max_size_bytes=max_size_bytes)
    try:
        inference = importlib.import_module("basic_pitch.inference")
    except ImportError:
        raise BasicPitchNotInstalledError(
            "Basic Pitch が見つかりません。`pip install bass-tab[ml]` でインストールしてください。"
        ) from None
    try:
        _, _, note_events = inference.predict(str(src))
    except Exception as e:
        raise TranscriptionError(f"Basic Pitch が失敗しました: {e}") from e

    # note_events の各要素: (開始秒, 終了秒, MIDI番号, 強さ, ピッチベンド)
    notes = [
        Note(start=float(ev[0]), duration=float(ev[1]) - float(ev[0]), midi=int(ev[2]))
        for ev in note_events
    ]
    return filter_notes(notes, min_midi, max_midi, min_duration)
