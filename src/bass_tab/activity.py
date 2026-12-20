"""ベースが鳴っていない区間の判定。分離ステムの音量（RMS）が曲全体に比べて小さい区間のノートを捨てる。

Demucs のベースステムには、ベースが休んでいる間も他楽器の小さな漏れが残る。
それを音程検出が拾ってしまうのを防ぐ。判定は曲全体のベースの音量に対する相対値で行う。
"""
from __future__ import annotations

import bisect
import importlib
import os
from collections.abc import Sequence

from .audio_load import load_mono
from .models import Note

FRAME_LENGTH = 2048  # RMS を測る窓（サンプル数）
HOP_LENGTH = 512
REFERENCE_PERCENTILE = 90.0  # 「ベースが鳴っているときの音量」とみなす百分位
SILENCE_RATIO = 0.1  # 基準音量のこの割合（約 -20dB）未満なら「ベースなし」の候補
MIN_SILENCE_SECONDS = 1.0  # これ以上続いた小さい区間だけを「ベースなし」とする（短い休符は残す）

Region = tuple[float, float]  # (開始秒, 終了秒)


def find_silent_regions(
    rms: Sequence[float],
    hop_seconds: float,
    silence_ratio: float = SILENCE_RATIO,
    min_silence_seconds: float = MIN_SILENCE_SECONDS,
    reference_percentile: float = REFERENCE_PERCENTILE,
) -> list[Region]:
    """RMS の列から「ベースなし」の区間 ``(開始秒, 終了秒)`` を返す（純粋関数）。

    基準音量は ``rms`` の ``reference_percentile`` 百分位。基準の ``silence_ratio`` 倍
    未満が ``min_silence_seconds`` 以上続いた区間だけを返す。
    """
    if hop_seconds <= 0:
        raise ValueError("hop_seconds は正の値にしてください")
    if not len(rms):
        return []
    ordered = sorted(rms)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * reference_percentile / 100)))
    threshold = ordered[idx] * silence_ratio
    if threshold <= 0:
        return []  # 全体が無音なら比べる基準がない
    regions: list[Region] = []
    run_start: int | None = None
    for i in range(len(rms) + 1):
        quiet = i < len(rms) and rms[i] < threshold
        if quiet and run_start is None:
            run_start = i
        elif not quiet and run_start is not None:
            start, end = run_start * hop_seconds, i * hop_seconds
            if end - start >= min_silence_seconds - 1e-9:
                regions.append((start, end))
            run_start = None
    return regions


def drop_notes_in_silence(notes: Sequence[Note], regions: Sequence[Region]) -> list[Note]:
    """``regions`` のどれかの中で始まるノートを捨てる（純粋関数）。区間は ``start <= t < end``。

    ``find_silent_regions`` の返す区間は時刻順で重ならない。念のため、順不同・重なりがあっても
    正しく動くよう、先に開始時刻で並べて重なりを併合してから二分探索で判定する
    （O((n + m) log m)）。
    """
    merged: list[Region] = []
    for s, e in sorted(regions):
        if e <= s:
            continue
        if merged and s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    starts = [s for s, _ in merged]
    kept: list[Note] = []
    for n in notes:
        i = bisect.bisect_right(starts, n.start) - 1
        if i >= 0 and n.start < merged[i][1]:
            continue
        kept.append(n)
    return kept


def measure_rms(wav_path: str | os.PathLike[str]) -> tuple[list[float], float]:
    """WAV の RMS 列と、1フレームの秒数を返す。librosa は呼び出し時に import する。"""
    y, sr = load_mono(wav_path)
    return rms_from_samples(y, sr)


def rms_from_samples(y, sr: float) -> tuple[list[float], float]:
    """読み込み済みの波形から RMS 列と1フレームの秒数を返す（ファイル I/O なし）。"""
    librosa = importlib.import_module("librosa")
    rms = librosa.feature.rms(y=y, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
    return [float(v) for v in rms], HOP_LENGTH / float(sr)
