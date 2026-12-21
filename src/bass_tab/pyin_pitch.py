"""単音の基音追跡（librosa の pYIN）。ベースのWAVからノート列を作る。

ベースは単音楽器なので、和音向けの Basic Pitch ではなく基本周波数を直接追う。
基音が弱く倍音が強い分離ステムでも、1オクターブ上にずれにくい。
"""
from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Sequence

from .audio_load import load_mono
from .models import DEFAULT_MAX_FRET, Note
from .transcribe import DEFAULT_MIN_DURATION, RawNote, TranscriptionError

# 調整しやすいよう定数にしている
SAMPLE_RATE = 22050  # 読み込み時にこの値へ揃える（pYIN を速くするため）
FMIN_NOTE = "B0"  # 検出する最低音（5弦ベースの B0 まで）
FMAX_NOTE = "G4"  # 検出する最高音
PYIN_FRAME_LENGTH = 4096
RMS_FRAME_LENGTH = 2048
HOP_LENGTH = 256
PYIN_CHUNK_SECONDS = 60  # pYIN のメモリを一定にするため、この秒数ごとに分けて処理する
PYIN_CHUNK_OVERLAP_SECONDS = 2  # 各チャンクの前後に付ける文脈（結合時に捨てる）
RANGE_MARGIN = 2 # チューニング由来の音域の外側に足す余裕（半音）
GATE_PERCENTILE = 95.0  # 「ベースが鳴っているときの音量」とみなす百分位
GATE_RATIO = 0.1  # 基準音量のこの割合未満のフレームは「ベースなし」
SMOOTH_WINDOW = 3  # 音高の中央値フィルタの窓幅（フレーム。約35ms）
MAX_FILL_GAP = 3  # 前後が同じ音程のとき、埋める無声の隙間の最大フレーム数
TUNING_MIN_FRAMES = 10  # これ未満の有声フレームでは補正しない
TUNING_MIN_CONSISTENCY = 0.5  # ずれの揃い具合（0〜1）がこれ未満なら補正しない
TUNING_WARN_CENTS = 20.0  # |補正量| がこれ以上なら警告する
TUNING_WARNING = "警告: 音源のチューニングが A=440Hz から {cents:+.0f} セントずれています。補正して音程を決めました"


class LibrosaNotInstalledError(TranscriptionError):
    """librosa が未導入。"""


def pyin_range_midi(
    tuning: Sequence[int] | None = None, max_fret: int = DEFAULT_MAX_FRET
) -> tuple[int, int] | None:
    """チューニングから pYIN で探す音域 ``(最低MIDI, 最高MIDI)`` を決める（純粋関数）。

    最低弦の少し下〜最高弦+max_fret の少し上。``tuning`` 省略時は None（既定の B0〜G4 を使う）。
    """
    if not tuning:
        return None
    return max(0, min(tuning) - RANGE_MARGIN), max(tuning) + max_fret + RANGE_MARGIN


def estimate_tuning_cents(f0_hz_list: Sequence[float]) -> float:
    """有声フレームの周波数から、A=440 基準のチューニングずれ（セント）を推定する（純粋関数）。

    各周波数の「最も近い半音からのずれ」を円周上の角度として平均するので、±50セント付近でも
    符号が飛ばない。結果は -50〜+50。フレームが ``TUNING_MIN_FRAMES`` 未満、または
    ずれがばらついて信頼できないときは 0 を返す。
    """
    sin_sum = cos_sum = 0.0
    count = 0
    for hz in f0_hz_list:
        if not (isinstance(hz, (int, float)) and math.isfinite(hz) and hz > 0):
            continue
        angle = 2 * math.pi * (69 + 12 * math.log2(hz / 440.0))  # 1半音で1周
        sin_sum += math.sin(angle)
        cos_sum += math.cos(angle)
        count += 1
    if count < TUNING_MIN_FRAMES or math.hypot(sin_sum, cos_sum) / count < TUNING_MIN_CONSISTENCY:
        return 0.0
    cents = math.atan2(sin_sum, cos_sum) / (2 * math.pi) * 100
    return 50.0 if cents == -50.0 else cents


def gate_mask(rms: Sequence[float], ratio: float = GATE_RATIO, percentile: float = GATE_PERCENTILE) -> list[bool]:
    """音量ゲート（純粋関数）。基準の ``ratio`` 倍以上なら True（ベースあり）。"""
    if not len(rms):
        return []
    ordered = sorted(rms)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * percentile / 100)))
    threshold = ordered[idx] * ratio
    if ordered[idx] <= 0:
        return [False] * len(rms)  # 全体が無音
    return [v >= threshold for v in rms]


def smooth_midis(
    midis: Sequence[int | None],
    window: int = SMOOTH_WINDOW,
    onset_frames: Sequence[int] = (),
    max_gap: int = MAX_FILL_GAP,
) -> list[int | None]:
    """フレームごとの MIDI 列の1〜2フレームの揺れを均す（純粋関数）。

    1. 音のあるフレームに、窓幅 ``window`` の中央値フィルタをかける。窓は ``window // 2`` 個ずつ前後を見る
       （偶数は直前の奇数と同じ）。窓幅 3 なら1フレームの飛びが消え、2フレームの飛びは残る。
       5 以上なら2フレームの飛びも消える。None のフレームは None のまま（音は付かない）。
       オンセットのフレームから新しい区間が始まり、窓は区間をまたがない（同音連打が潰れない）。
    2. 前後が同じ音程で、間の None が ``max_gap`` フレーム以下なら埋める。間にオンセットがあれば埋めない。
    """
    n = len(midis)
    if n == 0:
        return []
    out: list[int | None] = list(midis)
    onsets = {f for f in onset_frames if 0 <= f < n}
    half = window // 2
    if half >= 1:
        lo_bound = 0  # 現在の区間の先頭
        region_end = [0] * n  # 各フレームが属する区間の末尾（排他）
        starts = [0] * n
        for i in range(n):
            if i in onsets:
                lo_bound = i
            starts[i] = lo_bound
        end = n
        for i in range(n - 1, -1, -1):
            region_end[i] = end
            if i in onsets:
                end = i
        for i in range(n):
            if midis[i] is None:
                continue
            lo, hi = max(starts[i], i - half), min(region_end[i], i + half + 1)
            vals = sorted(m for m in midis[lo:hi] if m is not None)
            out[i] = vals[(len(vals) - 1) // 2]
    # 短い無声の隙間を埋める
    i = 0
    while i < n:
        if out[i] is not None:
            i += 1
            continue
        j = i
        while j < n and out[j] is None:
            j += 1
        if (
            0 < i
            and j < n
            and j - i <= max_gap
            and out[i - 1] == out[j]
            and not any(f in onsets for f in range(i, j + 1))
        ):
            for k in range(i, j):
                out[k] = out[j]
        i = j
    return out


def segment_notes(
    midis: Sequence[int | None],
    onset_frames: Sequence[int],
    hop_seconds: float,
    min_duration: float = DEFAULT_MIN_DURATION,
    confidences: Sequence[float] | None = None,
    velocities: Sequence[float] | None = None,
) -> tuple[list[Note], list[Note]]:
    """フレームごとの MIDI 番号（None = 音なし）を音符に区切る（純粋関数）。

    MIDI 番号が変わった所、またはオンセットのフレームで区切る。
    ``(min_duration 以上の音符, 短い断片も含む全ての音符)`` を返す。
    ``confidences``（フレームごとの有声確率）を渡すと、各音符の confidence に区間の平均（0〜1）を入れる。
    ``velocities``（フレームごとの RMS 音量）を渡すと、各音符の velocity に区間の平均を入れる。
    """
    onsets = set(onset_frames)
    segments: list[Note] = []
    cur_midi: int | None = None
    cur_start = 0
    for i in range(len(midis) + 1):
        m = midis[i] if i < len(midis) else None
        if cur_midi is not None and (m != cur_midi or i in onsets):
            conf = None
            if confidences is not None:
                vals = [min(1.0, max(0.0, float(c))) if math.isfinite(c) else 0.0 for c in confidences[cur_start:i]]
                conf = sum(vals) / len(vals) if vals else None
            velocity = None
            if velocities is not None:
                frames = velocities[cur_start:i]
                velocity = sum(frames) / len(frames) if frames else None
            segments.append(
                Note(cur_start * hop_seconds, (i - cur_start) * hop_seconds, cur_midi, conf, velocity)
            )
            cur_midi = None
        if cur_midi is None and m is not None:
            cur_midi, cur_start = m, i
    kept = [n for n in segments if n.duration >= min_duration - 1e-9]
    return kept, segments


def _pyin_chunked(librosa, np, y, sr: int, fmin: float, fmax: float):
    """pYIN を ``PYIN_CHUNK_SECONDS`` ごとに分けて呼び、フレーム列を結合する。

    チャンク長と重なりは HOP_LENGTH の倍数なので、フレーム位置は全体を一度に処理した場合と揃う。
    各チャンクの前後に ``PYIN_CHUNK_OVERLAP_SECONDS`` ぶんの文脈を付けて pYIN を呼び、
    重なり部分のフレームは捨てて中央部分だけを結合する（境界の0埋めや Viterbi のリセットの影響を避ける）。
    結合後に音符化するので、チャンク境界をまたぐ音は途切れない。
    """

    def run(part):
        return librosa.pyin(
            part, fmin=fmin, fmax=fmax, sr=sr, frame_length=PYIN_FRAME_LENGTH, hop_length=HOP_LENGTH
        )

    chunk = max(1, int(PYIN_CHUNK_SECONDS * sr) // HOP_LENGTH) * HOP_LENGTH
    if len(y) <= chunk:
        return run(y)
    overlap = max(0, int(PYIN_CHUNK_OVERLAP_SECONDS * sr) // HOP_LENGTH) * HOP_LENGTH
    f0s, voiceds, probs = [], [], []
    frames = chunk // HOP_LENGTH
    for start in range(0, len(y), chunk):
        a = max(0, start - overlap)
        b = min(len(y), start + chunk + overlap)
        f0, voiced, prob = run(y[a:b])
        first = (start - a) // HOP_LENGTH  # 前側の重なりのフレーム数（捨てる）
        last = start + chunk >= len(y)
        end = None if last else first + frames  # 中間チャンクは後ろの重なりも捨てる
        f0s.append(np.asarray(f0)[first:end])
        voiceds.append(np.asarray(voiced)[first:end])
        probs.append(None if prob is None else np.asarray(prob)[first:end])
    prob_all = None if any(p is None for p in probs) else np.concatenate(probs)
    return np.concatenate(f0s), np.concatenate(voiceds), prob_all


def detect_notes(
    y,
    sr: int,
    min_duration: float = DEFAULT_MIN_DURATION,
    tuning: Sequence[int] | None = None,
    max_fret: int = DEFAULT_MAX_FRET,
    notify: Callable[..., None] | None = None,
) -> tuple[list[Note], list[Note]]:
    """音声の配列から ``(音符, 短い断片を含む全ての音符)`` を取り出す。

    チューニングずれの警告は ``notify(message, warning=True)`` に渡す（省略時は出力しない）。

    ``tuning`` を渡すと、探す音域をその開放弦と ``max_fret`` から決める。省略時は B0〜G4。
    """
    librosa = importlib.import_module("librosa")
    import numpy as np

    span = pyin_range_midi(tuning, max_fret)
    if span is None:
        fmin, fmax = librosa.note_to_hz(FMIN_NOTE), librosa.note_to_hz(FMAX_NOTE)
    else:
        fmin, fmax = librosa.midi_to_hz(span[0]), librosa.midi_to_hz(span[1])
    f0, voiced, voiced_prob = _pyin_chunked(librosa, np, y, sr, fmin, fmax)
    rms = librosa.feature.rms(y=y, frame_length=RMS_FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
    n = min(len(f0), len(rms))
    gate = gate_mask([float(v) for v in rms[:n]])
    usable = [
        bool(voiced[i]) and gate[i] and not math.isnan(f0[i]) and f0[i] > 0 for i in range(n)
    ]
    cents = estimate_tuning_cents([float(f0[i]) for i in range(n) if usable[i]])
    if abs(cents) >= TUNING_WARN_CENTS and notify is not None:
        notify(TUNING_WARNING.format(cents=cents), warning=True)
    midis: list[int | None] = []
    for i in range(n):
        if usable[i]:
            midis.append(int(round(float(librosa.hz_to_midi(f0[i])) - cents / 100)))
        else:
            midis.append(None)
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, hop_length=HOP_LENGTH, backtrack=True)
    onsets = [int(f) for f in np.atleast_1d(onset_frames)]
    confidences = None if voiced_prob is None else [float(voiced_prob[i]) for i in range(n)]
    return segment_notes(
        smooth_midis(midis, onset_frames=onsets), onsets, HOP_LENGTH / sr, min_duration, confidences,
        [float(v) for v in rms[:n]],
    )


def transcribe_pyin(
    wav_path,
    min_duration: float = DEFAULT_MIN_DURATION,
    raw_out: list[RawNote] | None = None,
    tuning: Sequence[int] | None = None,
    max_fret: int = DEFAULT_MAX_FRET,
    notify: Callable[..., None] | None = None,
    stats=None,
) -> list[Note]:
    """WAV を pYIN で音符にする。``raw_out`` には短い断片を含む検出結果を追加する。"""
    try:
        librosa = importlib.import_module("librosa")
    except ImportError:
        raise LibrosaNotInstalledError(
            "librosa が見つかりません。`pip install bass-tab[ml]` でインストールしてください。"
        ) from None
    try:
        y, sr = load_mono(wav_path, SAMPLE_RATE)
        notes, everything = detect_notes(y, sr, min_duration, tuning, max_fret, notify)
    except Exception as e:
        raise TranscriptionError(f"pYIN が失敗しました: {e}") from e
    if stats is not None:
        stats.too_short += len(everything) - len(notes)
    if raw_out is not None:
        raw_out.extend(RawNote(n.start, n.start + n.duration, n.midi, 1.0, n.confidence) for n in everything)
    return notes
