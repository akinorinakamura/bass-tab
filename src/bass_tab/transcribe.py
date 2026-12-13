"""音程検出（Basic Pitch のラッパー）。ベースのWAVからノート列を作る。"""
from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Iterable

from .audio_input import DEFAULT_MAX_SIZE_BYTES, validate_audio_path
from .models import DEFAULT_MAX_FRET, STANDARD_TUNING, Note

# 経験的な既定値。後で調整できるよう filter_notes / transcribe の引数にしている
DEFAULT_MIN_MIDI = STANDARD_TUNING[0]  # E1 = 28
DEFAULT_MAX_MIDI = STANDARD_TUNING[-1] + DEFAULT_MAX_FRET  # G2 の24フレット = 67
DEFAULT_MIN_DURATION = 0.05  # 秒
DEFAULT_MERGE_GAP = 0.03  # 秒。同じ音程でこれ以内の隙間なら1つにまとめる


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


def clean_notes(
    notes: Iterable[Note],
    tuning: tuple[int, ...] = STANDARD_TUNING,
    max_fret: int = DEFAULT_MAX_FRET,
    min_duration: float = DEFAULT_MIN_DURATION,
    merge_gap: float = DEFAULT_MERGE_GAP,
) -> list[Note]:
    """ベースで弾ける音域のノートだけを残し、短い雑音を除き、重複を結合する（純粋関数）。

    音域は ``min(tuning)`` 〜 ``max(tuning) + max_fret``。同じ音程で隙間が
    ``merge_gap`` 以内のノートは1つにまとめ、長さは最初の開始から最後の終了まで。
    結果は start 昇順（同時刻は音程順）。
    """
    tuning = tuple(tuning)
    if not tuning:
        raise ValueError("tuning が空です")
    kept = filter_notes(notes, min(tuning), max(tuning) + max_fret, min_duration)
    merged: list[Note] = []
    last_by_midi: dict[int, int] = {}  # 音程 -> merged 内の添字
    for n in kept:
        i = last_by_midi.get(n.midi)
        if i is not None:
            prev = merged[i]
            if n.start - (prev.start + prev.duration) <= merge_gap + 1e-9:  # 浮動小数点誤差の許容
                end = max(prev.start + prev.duration, n.start + n.duration)
                merged[i] = Note(prev.start, end - prev.start, prev.midi)
                continue
        last_by_midi[n.midi] = len(merged)
        merged.append(n)
    return sorted(merged, key=lambda n: (n.start, n.midi))


def transcribe(
    bass_wav: str | os.PathLike[str],
    tuning: tuple[int, ...] = STANDARD_TUNING,
    max_fret: int = DEFAULT_MAX_FRET,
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
    cleaned = clean_notes(notes, tuning, max_fret, min_duration)
    print(f"ノイズ除去: {len(notes) - len(cleaned)} 個のノートを除外・結合しました", file=sys.stderr)
    return cleaned
