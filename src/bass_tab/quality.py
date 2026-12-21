"""検出結果の自己診断。ノート列から「検出品質が低そう」かを判定する（純粋関数）。

分離が不完全でボーカルやギターが混ざると、音域外・低信頼・極端に短いノート・
過剰な同時発音が増える。診断はTABの内容を変えず、警告の材料だけを作る。
ノートを除くのは、指定されたときだけ使う ``drop_quiet_notes`` のみ。
``find_playability_problems`` は、ノート列が弾けるかを調べる（verify コマンド用）。
"""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import median

from .fingering import assign_fingering, find_hard_passages
from .models import DEFAULT_MAX_FRET, STANDARD_TUNING, Note

# 経験的なしきい値（保守的）。調整しやすいよう一か所にまとめる
MIN_NOTES_FOR_CHECK = 20  # 検出した音（除いた分を含む）がこれ未満なら判定しない
MAX_OUT_OF_RANGE_RATE = 0.5  # 音域外として除いた率
MAX_LOW_CONFIDENCE_RATE = 0.5  # 低信頼として除いた率
MAX_TOO_SHORT_RATE = 0.5  # 極端に短いとして除いた率
MAX_POLYPHONY = 2  # ベースで同時に鳴る音数の目安（重音を考えて2）
MAX_POLYPHONY_EXCESS_RATE = 0.3  # 同時発音が上限を超えるノートの率

WARNING_LOW_QUALITY = "警告: 検出品質が低い可能性があります（{reasons}）。ベース以外の音が混ざっているかもしれません"


def drop_quiet_notes(notes: Iterable[Note], min_ratio: float) -> tuple[list[Note], int]:
    """音量が「曲全体の中央値 × ``min_ratio``」未満のノートを除く。``(残り, 除いた数)`` を返す。

    中央値は音量のあるノートだけで求める。音量が None のノートは判断できないので残す。
    """
    ns = list(notes)
    velocities = [n.velocity for n in ns if n.velocity is not None]
    if not velocities:
        return ns, 0
    threshold = median(velocities) * min_ratio
    kept = [n for n in ns if n.velocity is None or n.velocity >= threshold]
    return kept, len(ns) - len(kept)


def removal_rate(removed: int, kept: int) -> float:
    """除いた数 / (残った数 + 除いた数)。対象が0件なら 0.0。"""
    total = removed + kept
    return removed / total if total > 0 else 0.0


def polyphony_excess_rate(notes: Iterable[Note], max_polyphony: int = MAX_POLYPHONY) -> float:
    """開始時点で同時に鳴っている音が ``max_polyphony`` を超えるノートの割合（0〜1）。"""
    ns = list(notes)
    if not ns:
        return 0.0
    starts = sorted(n.start for n in ns)
    ends = sorted(n.start + n.duration for n in ns)
    over = 0
    for n in ns:
        # n.start までに始まった数 - n.start までに終わった数 = n.start に鳴っている数（n 自身を含む）
        active = bisect_right(starts, n.start) - bisect_right(ends, n.start)
        if active > max_polyphony:
            over += 1
    return over / len(ns)


@dataclass(frozen=True)
class QualityMetrics:
    note_count: int  # 残ったノート数
    detected_count: int  # 除いた分を含む検出数
    out_of_range_rate: float
    low_confidence_rate: float
    too_short_rate: float
    polyphony_excess_rate: float


def compute_quality(
    notes: Iterable[Note],
    out_of_range: int = 0,
    low_confidence: int = 0,
    too_short: int = 0,
    max_polyphony: int = MAX_POLYPHONY,
) -> QualityMetrics:
    """最終的なノート列と、除いた件数から各指標を計算する。"""
    ns = list(notes)
    return QualityMetrics(
        note_count=len(ns),
        detected_count=len(ns) + out_of_range + low_confidence + too_short,
        out_of_range_rate=removal_rate(out_of_range, len(ns)),
        low_confidence_rate=removal_rate(low_confidence, len(ns)),
        too_short_rate=removal_rate(too_short, len(ns)),
        polyphony_excess_rate=polyphony_excess_rate(ns, max_polyphony),
    )


def quality_reasons(metrics: QualityMetrics) -> list[str]:
    """しきい値を超えた指標の理由を返す。正常なら空。"""
    if metrics.detected_count < MIN_NOTES_FOR_CHECK:
        return []  # 少なすぎて率が不安定。ノート0件は別の警告が出る
    reasons: list[str] = []
    checks = [
        (metrics.out_of_range_rate, MAX_OUT_OF_RANGE_RATE, "音域外の音が多い"),
        (metrics.low_confidence_rate, MAX_LOW_CONFIDENCE_RATE, "低信頼の音が多い"),
        (metrics.too_short_rate, MAX_TOO_SHORT_RATE, "極端に短い音が多い"),
        (metrics.polyphony_excess_rate, MAX_POLYPHONY_EXCESS_RATE, "同時に鳴る音が多すぎる"),
    ]
    for rate, limit, label in checks:
        if rate > limit:
            reasons.append(f"{label}: {rate:.0%}")
    return reasons


def format_quality_warning(metrics: QualityMetrics) -> str | None:
    """警告文を返す。問題なければ None。"""
    reasons = quality_reasons(metrics)
    if not reasons:
        return None
    return WARNING_LOW_QUALITY.format(reasons="、".join(reasons))


PROBLEM_OUT_OF_RANGE = "out_of_range"  # どの弦でもフレット範囲に収まらない
PROBLEM_UNPRESSABLE = "unpressable"  # 単独では弾けるが、同時発音の中で押さえられない
PROBLEM_SHIFT = "shift"  # 大きなポジション移動


@dataclass(frozen=True)
class PlayabilityProblem:
    start: float  # 該当箇所の開始時刻（秒）
    kind: str  # PROBLEM_* のどれか
    midi: int | None = None  # 音の問題のとき、その MIDI 番号
    amount: int | None = None  # 移動の問題のとき、移動したフレット数


def find_playability_problems(
    notes: Iterable[Note],
    tuning: tuple[int, ...] = STANDARD_TUNING,
    max_fret: int = DEFAULT_MAX_FRET,
    max_span: int | None = None,
) -> list[PlayabilityProblem]:
    """ノート列の弾けない音と大きな移動を、開始時刻順に返す（純粋関数）。

    運指は TAB 生成と同じ ``assign_fingering`` で決める。ノートの補正や除去はしない。
    """
    result = assign_fingering(list(notes), tuning=tuning, max_fret=max_fret, max_span=max_span)
    problems: list[PlayabilityProblem] = []
    for note in result.unplayable:
        in_range = any(0 <= note.midi - open_midi <= max_fret for open_midi in tuning)
        kind = PROBLEM_UNPRESSABLE if in_range else PROBLEM_OUT_OF_RANGE
        problems.append(PlayabilityProblem(start=note.start, kind=kind, midi=note.midi))
    # 和音のフレット幅は assign_fingering が制限するので、ここでは移動だけを拾う
    problems += [
        PlayabilityProblem(start=h.start, kind=PROBLEM_SHIFT, amount=h.amount)
        for h in find_hard_passages(result.assignments)
        if h.kind == "shift"
    ]
    return sorted(problems, key=lambda p: p.start)
