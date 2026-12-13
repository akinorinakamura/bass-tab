"""ノート列 → 弦・フレットの割り当て（貪欲法）。

純粋関数のみ。モデルやファイルには依存しない。
弦番号は「最も高い弦が 1」（標準4弦ベースなら G=1, D=2, A=3, E=4）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

# 低い弦から高い弦の順の開放弦 MIDI 番号（E1 A1 D2 G2）
STANDARD_TUNING: tuple[int, ...] = (28, 33, 38, 43)
DEFAULT_MAX_FRET = 24
# 同時発音とみなす開始時刻の差（秒）
CHORD_TOLERANCE = 0.02
# 和音で押さえるフレット幅の上限（開放弦は除く）
MAX_CHORD_SPAN = 4


@dataclass(frozen=True)
class Note:
    start: float  # 開始時刻（秒）
    duration: float  # 長さ（秒）
    midi: int  # MIDI ノート番号


@dataclass(frozen=True)
class Assignment:
    note: Note
    string: int  # 1 = 最も高い弦
    fret: int  # 0 = 開放弦


@dataclass
class FingeringResult:
    assignments: list[Assignment] = field(default_factory=list)
    unplayable: list[Note] = field(default_factory=list)


def _candidates(
    midi: int, tuning: tuple[int, ...], max_fret: int
) -> list[tuple[int, int]]:
    """(弦インデックス(0=最低弦), フレット) の候補一覧。"""
    return [
        (i, midi - open_midi)
        for i, open_midi in enumerate(tuning)
        if 0 <= midi - open_midi <= max_fret
    ]


def _cost(combo: tuple[tuple[int, int], ...], prev_fret: int | None) -> tuple:
    frets = [f for _, f in combo]
    fretted = [f for f in frets if f > 0]
    ref = 0 if prev_fret is None else prev_fret
    move = sum(abs(f - ref) for f in fretted)
    return (move, sum(frets))


def _valid(combo: tuple[tuple[int, int], ...]) -> bool:
    strings = [s for s, _ in combo]
    if len(set(strings)) != len(strings):
        return False
    fretted = [f for _, f in combo if f > 0]
    return not fretted or max(fretted) - min(fretted) <= MAX_CHORD_SPAN


def _assign_group(
    group: list[Note],
    tuning: tuple[int, ...],
    max_fret: int,
    prev_fret: int | None,
) -> tuple[list[tuple[Note, int, int]], list[Note]]:
    # 押さえられる音数を最大にし、同数ならコスト最小の組み合わせを選ぶ。
    # 弦の重複をバックトラックの途中で枝刈りするので、
    # 探索量は弦数で抑えられる（グループが大きくても爆発しない）。
    cands = [_candidates(n.midi, tuning, max_fret) for n in group]
    playable = [i for i, c in enumerate(cands) if c]
    best: list = [None]  # [(キー, {音のindex: (弦, フレット)})]

    def search(pos: int, used: frozenset, picked: dict) -> None:
        if pos == len(playable):
            if picked:
                key = (-len(picked), _cost(tuple(picked.values()), prev_fret))
                if best[0] is None or key < best[0][0]:
                    best[0] = (key, dict(picked))
            return
        # 残りを全部採用しても現在の最良の音数に届かないなら打ち切る
        if best[0] is not None and len(picked) + len(playable) - pos < -best[0][0][0]:
            return
        idx = playable[pos]
        for s, f in cands[idx]:
            if s in used:
                continue
            picked[idx] = (s, f)
            if _valid(tuple(picked.values())):
                search(pos + 1, used | {s}, picked)
            del picked[idx]
        search(pos + 1, used, picked)

    search(0, frozenset(), {})
    chosen_map = best[0][1] if best[0] else {}
    chosen = [(group[i], s, f) for i, (s, f) in sorted(chosen_map.items())]
    unplayable = [n for i, n in enumerate(group) if i not in chosen_map]
    return chosen, unplayable


def assign_fingering(
    notes: list[Note],
    tuning: tuple[int, ...] = STANDARD_TUNING,
    max_fret: int = DEFAULT_MAX_FRET,
) -> FingeringResult:
    """ノート列に弦・フレットを割り当てる。

    直前の音とのフレット移動が最小になる候補を貪欲に選ぶ。
    出せない音は例外にせず ``unplayable`` に入れる。
    ``tuning`` は低い弦から高い弦の順（昇順）の開放弦 MIDI 番号。
    弦番号は 1 = 最も高い弦。
    制約（フェーズ2で扱う）：前の音がまだ鳴っている間の弦の占有は考慮しない。
    """
    tuning = tuple(tuning)
    if not tuning or list(tuning) != sorted(tuning):
        raise ValueError("tuning は低い弦から高い弦の昇順で指定してください")
    if max_fret < 0:
        raise ValueError("max_fret は 0 以上にしてください")
    n_strings = len(tuning)
    result = FingeringResult()
    ordered = sorted(notes, key=lambda n: (n.start, n.midi))
    prev_fret: int | None = None

    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j].start - ordered[i].start <= CHORD_TOLERANCE:
            j += 1
        group = ordered[i:j]
        i = j

        chosen, bad = _assign_group(group, tuning, max_fret, prev_fret)
        result.unplayable += bad
        for note, s, f in chosen:
            result.assignments.append(Assignment(note, n_strings - s, f))
        fretted = [f for _, _, f in chosen if f > 0]
        if fretted:
            prev_fret = round(sum(fretted) / len(fretted))
    result.unplayable.sort(key=lambda n: (n.start, n.midi))
    return result
