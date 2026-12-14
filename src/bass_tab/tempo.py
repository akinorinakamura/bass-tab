"""BPM検出（librosa のラッパー）。失敗したら既定値に戻す。"""
from __future__ import annotations

import importlib
import math
import os
import warnings
from dataclasses import dataclass

from .audio_load import SAMPLE_RATE
from .audio_input import DEFAULT_MAX_SIZE_BYTES, validate_audio_path

DEFAULT_BPM = 120.0
MIN_BPM = 40.0
MAX_BPM = 240.0


def is_valid_bpm(bpm: float) -> bool:
    return MIN_BPM <= bpm <= MAX_BPM  # NaN は False になる


@dataclass(frozen=True)
class Tempo:
    bpm: float
    offset: float = 0.0  # 最初のビートの時刻（秒）。検出失敗時は 0
    beats: tuple[float, ...] = ()  # 検出したビート時刻（秒）。検出失敗時は空
    warning: str | None = None  # BPM検出に失敗して既定値にしたときの理由。成功時は None


def detect_tempo(
    wav_path: str | os.PathLike[str], max_size_bytes: int = DEFAULT_MAX_SIZE_BYTES
) -> Tempo:
    """WAV のBPMと最初のビート時刻・ビート列を推定する。

    BPM の失敗・範囲外のときは DEFAULT_BPM（オフセット0）を返し、理由を ``Tempo.warning`` に入れる
    （warnings.warn は使わない。表示は呼び出し側が行う）。
    ビート位置だけ取れなかったときは、BPM はそのままでオフセット0・ビート列なしにする。
    librosa は呼び出し時に初めて import する。
    """
    try:
        src = validate_audio_path(wav_path, max_size_bytes=max_size_bytes)
        librosa = importlib.import_module("librosa")
        y, sr = librosa.load(str(src), sr=SAMPLE_RATE, mono=True)
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(tempo[0] if hasattr(tempo, "__len__") else tempo)
    except Exception as e:
        return Tempo(
            DEFAULT_BPM, warning=f"BPMを検出できませんでした（{e}）。{DEFAULT_BPM:g} を使います"
        )
    if not is_valid_bpm(bpm):
        return Tempo(
            DEFAULT_BPM,
            warning=f"検出したBPM（{bpm:g}）が範囲外です。{DEFAULT_BPM:g} を使います",
        )
    try:
        times = [float(t) for t in librosa.frames_to_time(beat_frames, sr=sr)]
        if not times or any(not math.isfinite(t) or t < 0 for t in times):
            raise ValueError("ビートがありません")
        if any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("ビート時刻が増加していません")
    except Exception:
        return Tempo(bpm)
    return Tempo(bpm, times[0], tuple(times))


def detect_bpm(
    wav_path: str | os.PathLike[str], max_size_bytes: int = DEFAULT_MAX_SIZE_BYTES
) -> float:
    """WAV のBPMだけを返す（``detect_tempo`` の簡易版）。"""
    tempo = detect_tempo(wav_path, max_size_bytes=max_size_bytes)
    if tempo.warning:
        warnings.warn(tempo.warning, stacklevel=2)
    return tempo.bpm
