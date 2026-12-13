"""BPM検出（librosa のラッパー）。失敗したら既定値に戻す。"""
from __future__ import annotations

import importlib
import os
import warnings

from .audio_input import DEFAULT_MAX_SIZE_BYTES, validate_audio_path

DEFAULT_BPM = 120.0
MIN_BPM = 40.0
MAX_BPM = 240.0


def is_valid_bpm(bpm: float) -> bool:
    return MIN_BPM <= bpm <= MAX_BPM  # NaN は False になる


def detect_bpm(
    wav_path: str | os.PathLike[str], max_size_bytes: int = DEFAULT_MAX_SIZE_BYTES
) -> float:
    """WAV のBPMを推定する。失敗・範囲外のときは警告を出して DEFAULT_BPM を返す。

    librosa は呼び出し時に初めて import する。
    """
    try:
        src = validate_audio_path(wav_path, max_size_bytes=max_size_bytes)
        librosa = importlib.import_module("librosa")
        y, sr = librosa.load(str(src), sr=None, mono=True)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(tempo[0] if hasattr(tempo, "__len__") else tempo)
    except Exception as e:
        warnings.warn(f"BPMを検出できませんでした（{e}）。{DEFAULT_BPM:g} を使います", stacklevel=2)
        return DEFAULT_BPM
    if not is_valid_bpm(bpm):
        warnings.warn(
            f"検出したBPM（{bpm:g}）が範囲外です。{DEFAULT_BPM:g} を使います", stacklevel=2
        )
        return DEFAULT_BPM
    return bpm
