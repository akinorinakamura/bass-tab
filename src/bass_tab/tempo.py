"""BPM検出（librosa のラッパー）。失敗したら既定値に戻す。"""
from __future__ import annotations

import bisect
import importlib
import math
import os
import statistics
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

from .audio_load import SAMPLE_RATE
from .audio_input import DEFAULT_MAX_SIZE_BYTES, validate_audio_path
from .models import Note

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


def _tempo_to_float(tempo: object) -> float:
    """beat_track の tempo（スカラー・0次元・1次元配列）を float にする。"""
    if hasattr(tempo, "ravel"):  # numpy 配列（0次元も1次元になる）
        tempo = tempo.ravel()[0]
    elif isinstance(tempo, Sequence):
        tempo = tempo[0]
    return float(tempo)  # type: ignore[arg-type]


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
        bpm = _tempo_to_float(tempo)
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


def apply_first_beat(first_beat: float, beats: Sequence[float]) -> tuple[float, int]:
    """利用者が指定した1小節目の頭（秒）→ (offset, 小節頭にするビート番号)（純粋関数）。

    ビート列があるときは指定値に最も近い検出拍を頭にする（同じ近さなら前の拍）。
    ビート列がないとき（BPM指定・検出失敗）は指定値そのものを起点にする。
    """
    if not beats:
        return first_beat, 0
    index = min(range(len(beats)), key=lambda i: abs(beats[i] - first_beat))
    return beats[index], index


DOWNBEAT_TOLERANCE = 0.25  # 拍の近くで始まるとみなすずれ（拍の間隔に対する比）
DOWNBEAT_MARGIN = 1.2  # 2番目の位相の何倍以上なら「差がはっきりしている」とみなすか
MIN_BARS_FOR_DOWNBEAT = 2  # 推定に必要な小節数
MIN_DOWNBEAT_PITCH_DROP = 3.0  # 最初の拍より平均がこの半音数以上低くないと、小節の頭を変えない


def estimate_downbeat(notes: Sequence[Note], beats: Sequence[float], beats_per_bar: int) -> int:
    """ノート列から、1小節目の頭にする検出拍の番号（0〜beats_per_bar-1）を推定する（純粋関数）。

    拍の近くで始まる音を、数（1点）・長さ（最大2拍ぶん）・低さ（中央値より低い分、最大1点）で採点し、
    拍の位相ごとに1拍あたりの平均を比べる。材料が少ない・差がはっきりしないときは 0（最初の拍）。
    長さの違いはありふれたリズム（4分・4分・2分など）でも出るため、0 以外を返すのは、
    その位相の平均音高が最初の拍の位相よりはっきり低いときに限る。
    """
    if beats_per_bar < 2 or len(beats) < 2 or not notes:
        return 0
    interval = statistics.median(b - a for a, b in zip(beats, beats[1:]))
    if not interval > 0:
        return 0
    median_midi = statistics.median(n.midi for n in notes)
    totals = [0.0] * beats_per_bar
    counts = [0] * beats_per_bar
    midi_totals = [0] * beats_per_bar
    hits: list[int] = []
    for n in notes:
        i = bisect.bisect_left(beats, n.start)
        nearest = min((j for j in (i - 1, i) if 0 <= j < len(beats)), key=lambda j: abs(beats[j] - n.start))
        if abs(beats[nearest] - n.start) > interval * DOWNBEAT_TOLERANCE:
            continue
        length = min(max(n.duration, 0.0) / interval, 2.0)
        lowness = min(max(median_midi - n.midi, 0) / 12, 1.0)
        totals[nearest % beats_per_bar] += 1.0 + length + lowness
        counts[nearest % beats_per_bar] += 1
        midi_totals[nearest % beats_per_bar] += n.midi
        hits.append(nearest)
    if not hits or max(hits) - min(hits) + 1 < beats_per_bar * MIN_BARS_FOR_DOWNBEAT:
        return 0
    # 曲の途中で始まる・終わる場合に偏らないよう、音がある範囲の拍数で割る
    span = [0] * beats_per_bar
    for i in range(min(hits), max(hits) + 1):
        span[i % beats_per_bar] += 1
    scores = [total / size for total, size in zip(totals, span)]
    best = max(range(beats_per_bar), key=scores.__getitem__)
    second = max(s for i, s in enumerate(scores) if i != best)
    if counts[best] < MIN_BARS_FOR_DOWNBEAT or scores[best] < second * DOWNBEAT_MARGIN:
        return 0
    # 最初の拍の位相に音がないときは、高さを比べられないので変えない
    if best == 0 or counts[0] == 0:
        return 0
    if midi_totals[0] / counts[0] - midi_totals[best] / counts[best] < MIN_DOWNBEAT_PITCH_DROP:
        return 0
    return best


@dataclass(frozen=True)
class TempoCheck:
    unstable: bool  # ビート間隔のばらつきが閾値を超えた
    variation: float  # ビート間隔の変動係数（標準偏差 / 平均）。判定できないときは 0
    alternative_bpm: float | None = None  # 検出BPMが倍・半分にずれていそうなときの代替BPM

    @property
    def should_warn(self) -> bool:
        return self.unstable or self.alternative_bpm is not None


MAX_BEAT_VARIATION = 0.15  # これを超えるとテンポが揺れているとみなす
MIN_BEATS_FOR_CHECK = 4  # 判定に必要な最小ビート数
RATIO_TOLERANCE = 0.1  # 倍・半分とみなす比率の許容誤差


def check_tempo(bpm: float, beats: Sequence[float]) -> TempoCheck:
    """ビート列から、テンポの揺れと倍・半分のずれを調べる純粋関数。

    ビートが少ない・不正なときは問題なし（警告なし）として返す。自動補正はしない。
    """
    if len(beats) < MIN_BEATS_FOR_CHECK:
        return TempoCheck(False, 0.0)
    intervals = [b - a for a, b in zip(beats, beats[1:])]
    if any(not math.isfinite(i) or i <= 0 for i in intervals):
        return TempoCheck(False, 0.0)
    mean = sum(intervals) / len(intervals)
    variance = sum((i - mean) ** 2 for i in intervals) / len(intervals)
    variation = math.sqrt(variance) / mean
    ordered = sorted(intervals)
    mid = len(ordered) // 2
    median = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
    beat_bpm = 60.0 / median
    alternative = None
    if bpm > 0:
        ratio = beat_bpm / bpm
        if (abs(ratio - 2.0) <= 2.0 * RATIO_TOLERANCE or abs(ratio - 0.5) <= 0.5 * RATIO_TOLERANCE) and is_valid_bpm(
            beat_bpm
        ):
            alternative = beat_bpm
    return TempoCheck(variation > MAX_BEAT_VARIATION, variation, alternative)


def format_tempo_warning(check: TempoCheck) -> str:
    """テンポ警告文（1行）を作る。警告なしなら空文字。"""
    if not check.should_warn:
        return ""
    reasons = []
    if check.unstable:
        reasons.append("曲のテンポが一定でない可能性があります")
    if check.alternative_bpm is not None:
        reasons.append(f"BPMが倍または半分に検出された可能性があります（候補: {check.alternative_bpm:.0f}）")
    return f"警告: {'。また、'.join(reasons)}。リズムが崩れる場合は --bpm で指定してください"


def detect_bpm(
    wav_path: str | os.PathLike[str], max_size_bytes: int = DEFAULT_MAX_SIZE_BYTES
) -> float:
    """WAV のBPMだけを返す（``detect_tempo`` の簡易版）。"""
    tempo = detect_tempo(wav_path, max_size_bytes=max_size_bytes)
    if tempo.warning:
        warnings.warn(tempo.warning, stacklevel=2)
    return tempo.bpm
