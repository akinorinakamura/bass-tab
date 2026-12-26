"""音程検出（Basic Pitch のラッパー）。ベースのWAVからノート列を作る。"""
from __future__ import annotations

import contextlib
import importlib
import os
import sys
from bisect import bisect_right
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import NamedTuple

from .audio_input import DEFAULT_MAX_SIZE_BYTES, validate_audio_path
from .fingering import fold_to_range
from .models import DEFAULT_MAX_FRET, STANDARD_TUNING, Note

# 経験的な既定値。後で調整できるよう filter_notes / transcribe の引数にしている
DEFAULT_MIN_MIDI = STANDARD_TUNING[0]  # E1 = 28
DEFAULT_MAX_MIDI = STANDARD_TUNING[-1] + DEFAULT_MAX_FRET  # G2 の24フレット = 67
DEFAULT_MIN_DURATION = 0.05  # 秒
DEFAULT_MERGE_GAP = 0.03  # 秒。同じ音程でこれ以内の隙間なら1つにまとめる


# Basic Pitch への引数（ベース向け）。調整しやすいよう定数にしている
BASS_MIN_FREQUENCY = 30.0  # Hz
BASS_MAX_FREQUENCY = 400.0  # Hz
BASS_ONSET_THRESHOLD = 0.6  # Basic Pitch の既定は 0.5
BASS_FRAME_THRESHOLD = 0.4  # Basic Pitch の既定は 0.3
MIN_AMPLITUDE = 0.3  # これ未満の強さのノートは捨てる
OCTAVE_AMPLITUDE_RATIO = 0.5  # 1オクターブ下の強さが上の音の何割以上なら、上を倍音とみなすか
SAME_STRENGTH_STEP = 0.1  # 強さがこの刻みで同じなら「同程度」として低い音を優先する
_EPS = 1e-9


class RawNote(NamedTuple):
    """Basic Pitch の note_events から取り出した、強さ付きのノート。"""

    start: float
    end: float
    midi: int
    amplitude: float
    confidence: float | None = None  # 検出方式が出すときだけ（pYIN の有声確率の平均）


def drop_low_confidence(notes: Iterable[Note], min_confidence: float) -> tuple[list[Note], int]:
    """信頼度が ``min_confidence`` 未満のノートを除く（純粋関数）。``(残り, 除いた数)`` を返す。

    信頼度が None のノート（Basic Pitch やCSV由来）は判断できないので残す。
    """
    kept: list[Note] = []
    dropped = 0
    for n in notes:
        if n.confidence is not None and n.confidence < min_confidence:
            dropped += 1
        else:
            kept.append(n)
    return kept, dropped


MAX_TRANSPOSE = 12  # --transpose の上限（±半音）


def transpose_notes(
    notes: Iterable[Note],
    semitones: int,
    tuning: tuple[int, ...] = STANDARD_TUNING,
    max_fret: int = DEFAULT_MAX_FRET,
    fold_octave: bool = False,
) -> tuple[list[Note], int]:
    """全ノートの midi を ``semitones`` だけずらす（純粋関数）。``(ノート列, 音域外として除いた数)`` を返す。

    移調で音域（``min(tuning)`` 〜 ``max(tuning) + max_fret``）の外に出た音は、
    ``fold_octave`` が真ならオクターブ移動で収め、偽なら既存の音域処理と同じく除く。
    0 のときは何も変えない。開始時刻・長さ・信頼度は保つ。
    """
    if not tuning:
        raise ValueError("tuning が空です")
    moved = [replace(n, midi=n.midi + semitones) for n in notes]
    if semitones == 0:
        return moved, 0
    low, high = min(tuning), max(tuning) + max_fret
    if fold_octave:
        return fold_to_range(moved, tuning, max_fret), 0
    kept = [n for n in moved if low <= n.midi <= high]
    return kept, len(moved) - len(kept)


@dataclass
class TranscribeStats:
    """後処理で動かした・落とした音の件数（要約表示用）。"""

    out_of_range: int = 0  # 音域外として除外した数
    octave_folded: int = 0  # オクターブ補正で動かした数
    too_short: int = 0  # 最小ノート長（--min-note-ms）未満として除外した数


def count_out_of_range(notes: Iterable[Note], min_midi: int, max_midi: int) -> int:
    """音域（min_midi〜max_midi）の外にあるノートの数。"""
    return sum(1 for n in notes if not min_midi <= n.midi <= max_midi)


class TranscriptionError(Exception):
    """音程検出に失敗した。"""


class BasicPitchNotInstalledError(TranscriptionError):
    """Basic Pitch が未導入。"""


def filter_by_amplitude(
    notes: Iterable[RawNote], min_amplitude: float = MIN_AMPLITUDE
) -> list[RawNote]:
    """強さが ``min_amplitude`` 未満のノートを捨てる（純粋関数）。"""
    return [n for n in notes if n.amplitude >= min_amplitude]


def _overlaps(a: RawNote, b: RawNote) -> bool:
    return a.start < b.end - _EPS and b.start < a.end - _EPS


def _find_harmonics(items: list[RawNote], octave_ratio: float) -> set[int]:
    """倍音とみなして捨てる音の添字。start 順に走査し、時間が重なりうる音だけを比べる。"""
    order = sorted(range(len(items)), key=lambda i: items[i].start)
    harmonic: set[int] = set()
    active: list[int] = []  # 現在の開始時刻より後まで続いている音
    for j in order:
        b = items[j]
        active = [i for i in active if items[i].end - _EPS > b.start]
        for i in active:
            a = items[i]
            if not _overlaps(a, b):
                continue
            for hi_i, hi, lo in ((i, a, b), (j, b, a)):
                if hi.midi - lo.midi in (12, 24) and lo.amplitude >= hi.amplitude * octave_ratio:
                    harmonic.add(hi_i)
        active.append(j)
    return harmonic


def to_monophonic(
    notes: Iterable[RawNote],
    octave_ratio: float = OCTAVE_AMPLITUDE_RATIO,
) -> list[RawNote]:
    """時間が重なるノートを1つに絞り、同時に鳴る音をなくす（純粋関数）。

    1. 重なる音のうち、ちょうど1〜2オクターブ下の音があり、その強さが上の音の
       ``octave_ratio`` 倍以上なら、上の音は倍音とみなして捨てる。
    2. 残りを「強い順（同程度なら低い音）」に採用し、採用済みと重なるものは捨てる。
    結果は start 昇順。
    """
    items = list(notes)
    harmonic = _find_harmonics(items, octave_ratio)
    candidates = [n for i, n in enumerate(items) if i not in harmonic]
    candidates.sort(
        key=lambda n: (-int(n.amplitude / SAME_STRENGTH_STEP + _EPS), n.midi, n.start)
    )
    # 採用済みは互いに重ならないので start 順なら end も順になる。二分探索で近傍だけ調べる
    chosen: list[RawNote] = []
    starts: list[float] = []
    for n in candidates:
        pos = bisect_right(starts, n.start)
        clash = False
        j = pos - 1
        while j >= 0:  # start が n 以前のもの：end が n の開始より前になったら打ち切る
            c = chosen[j]
            if _overlaps(n, c):
                clash = True
                break
            if c.end - _EPS <= n.start:
                break
            j -= 1
        if not clash:
            j = pos
            while j < len(chosen) and chosen[j].start < n.end - _EPS:
                if _overlaps(n, chosen[j]):
                    clash = True
                    break
                j += 1
        if not clash:
            chosen.insert(pos, n)
            starts.insert(pos, n.start)
    return sorted(chosen, key=lambda n: (n.start, n.midi))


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
    # 断片を結合してから最小長を判定するため、まず音域だけで絞る
    kept = filter_notes(notes, min(tuning), max(tuning) + max_fret, 0.0)
    merged: list[Note] = []
    last_by_midi: dict[int, int] = {}  # 音程 -> merged 内の添字
    for n in kept:
        i = last_by_midi.get(n.midi)
        if i is not None:
            prev = merged[i]
            if n.start - (prev.start + prev.duration) <= merge_gap + 1e-9:  # 浮動小数点誤差の許容
                end = max(prev.start + prev.duration, n.start + n.duration)
                velocity = max((v for v in (prev.velocity, n.velocity) if v is not None), default=None)
                merged[i] = Note(prev.start, end - prev.start, prev.midi, velocity=velocity)
                continue
        last_by_midi[n.midi] = len(merged)
        merged.append(n)
    return filter_notes(merged, min(tuning), max(tuning) + max_fret, min_duration)


Notify = Callable[..., None]  # notify(message: str, warning: bool = False)


def _fold(
    notes: list[Note],
    tuning: tuple[int, ...],
    max_fret: int,
    enabled: bool,
    notify: Notify | None = None,
    stats: TranscribeStats | None = None,
) -> list[Note]:
    """``enabled`` のとき音域外の音を補正し、補正数を ``notify`` に知らせる。"""
    if not enabled or not tuning:
        return notes
    folded = fold_to_range(notes, tuning, max_fret)
    count = sum(1 for a, b in zip(notes, folded) if a.midi != b.midi)
    if stats is not None:
        stats.octave_folded += count
    if count and notify is not None:
        notify(f"オクターブ補正: {count} 音を弾ける音域に移動しました")
    return folded


ENGINES = ("pyin", "basic-pitch")
DEFAULT_ENGINE = "pyin"


def transcribe(
    bass_wav: str | os.PathLike[str],
    tuning: tuple[int, ...] = STANDARD_TUNING,
    max_fret: int = DEFAULT_MAX_FRET,
    min_duration: float = DEFAULT_MIN_DURATION,
    max_size_bytes: int = DEFAULT_MAX_SIZE_BYTES,
    raw_out: list[RawNote] | None = None,
    engine: str = DEFAULT_ENGINE,
    fold_octave: bool = False,
    notify: Notify | None = None,
    stats: TranscribeStats | None = None,
    transpose: int = 0,
) -> list[Note]:
    """ベースのWAVから Note 列を取り出す。モデルは呼び出し時に初めて import する。

    ``engine`` は ``"pyin"``（既定。単音の基音追跡）か ``"basic-pitch"``。
    ``raw_out`` を渡すと、生の検出結果をそこへ追加する（デバッグ用）。
    ``fold_octave`` が真なら、音域フィルタの前に音域外の音をオクターブ移動で音域内に収め、
    補正した数を ``notify`` に渡す。
    ``notify(message, warning=False)`` は情報・警告メッセージを受け取る関数で、
    省略時は何も出力しない（表示するかどうかは呼び出し側が決める）。
    ``stats`` を渡すと、音域外で除外した数とオクターブ補正した数を加算する。
    ``transpose`` は、検出後に呼び出し側が移調する半音数。移調前の音が移調後に弾ける音域へ入るよう、
    検出・補正・音域フィルタの音域を ``-transpose`` だけずらす。戻り値は移調前の音程のまま。
    ただし pYIN の探索音域は、ずらす前の調弦の分も含めて狭めない。
    """
    if engine not in ENGINES:
        raise ValueError(f"engine は {', '.join(ENGINES)} のどれかにしてください: {engine}")
    original_tuning = tuple(tuning)
    tuning = tuple(t - transpose for t in original_tuning)
    freq_scale = 2.0 ** (-transpose / 12)
    src = validate_audio_path(bass_wav, max_size_bytes=max_size_bytes)
    if engine == "pyin":
        from .pyin_pitch import transcribe_pyin

        # 探索音域は移調で狭めない（音域外の除外・補正は検出後に行う）
        search_tuning = tuple(sorted({*original_tuning, *tuning}))
        detected = transcribe_pyin(src, min_duration, raw_out, search_tuning, max_fret, notify, stats)
        notes = _fold(detected, tuning, max_fret, fold_octave, notify, stats)
        if stats is not None:
            stats.out_of_range += count_out_of_range(notes, min(tuning), max(tuning) + max_fret)
        # 同じ高さの連打を結合しないよう、clean_notes ではなく音域・長さだけを絞る
        return filter_notes(notes, min(tuning), max(tuning) + max_fret, min_duration)
    try:
        inference = importlib.import_module("basic_pitch.inference")
    except ImportError:
        raise BasicPitchNotInstalledError(
            'Basic Pitch が見つかりません。`pip install ".[basic-pitch]"` でインストールしてください（Python 3.11 を推奨）。'
        ) from None
    try:
        # Basic Pitch は進捗を print するので、TABの標準出力に混ざらないようにする
        with contextlib.redirect_stdout(sys.stderr):
            _, _, note_events = inference.predict(
                str(src),
                onset_threshold=BASS_ONSET_THRESHOLD,
                frame_threshold=BASS_FRAME_THRESHOLD,
                minimum_frequency=BASS_MIN_FREQUENCY * freq_scale,
                maximum_frequency=BASS_MAX_FREQUENCY * freq_scale,
            )
    except Exception as e:
        raise TranscriptionError(f"Basic Pitch が失敗しました: {e}") from e

    # note_events の各要素: (開始秒, 終了秒, MIDI番号, 強さ, ピッチベンド)
    raw = [RawNote(float(ev[0]), float(ev[1]), int(ev[2]), float(ev[3])) for ev in note_events]
    if raw_out is not None:
        raw_out.extend(raw)
    mono = to_monophonic(filter_by_amplitude(raw))
    notes = [
        Note(start=r.start, duration=r.end - r.start, midi=r.midi, velocity=r.amplitude) for r in mono
    ]
    notes = _fold(notes, tuning, max_fret, fold_octave, notify, stats)
    if stats is not None:
        stats.out_of_range += count_out_of_range(notes, min(tuning), max(tuning) + max_fret)
    cleaned_all = clean_notes(notes, tuning, max_fret, 0.0)
    cleaned = [n for n in cleaned_all if n.duration >= min_duration]
    if stats is not None:
        stats.too_short += len(cleaned_all) - len(cleaned)
    if notify is not None:
        notify(f"ノイズ除去: {len(notes) - len(cleaned)} 個のノートを除外・結合しました")
    return cleaned
