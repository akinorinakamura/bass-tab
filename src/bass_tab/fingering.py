"""ノート列 → 弦・フレットの割り当て（貪欲法）。

純粋関数のみ。モデルやファイルには依存しない。
弦番号は「最も高い弦が 1」（標準4弦ベースなら G=1, D=2, A=3, E=4）。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from bass_tab.models import DEFAULT_MAX_FRET, STANDARD_TUNING, Assignment, Note

# 同時発音とみなす開始時刻の差（秒）
CHORD_TOLERANCE = 0.02
# 和音で押さえるフレット幅の上限（開放弦は除く）
MAX_CHORD_SPAN = 4
# 1グループで探索対象にする音数の上限（弦数に対する倍率）
MAX_GROUP_CANDIDATES_PER_STRING = 2
# これを超えるフレット移動を「ポジション移動」として数える
POSITION_SHIFT_THRESHOLD = 5
# 警告（find_hard_passages）の既定値。実曲で見直しやすいよう定数にしてある
HARD_SHIFT_THRESHOLD = POSITION_SHIFT_THRESHOLD
HARD_CHORD_SPAN = MAX_CHORD_SPAN


@dataclass
class FingeringResult:
    assignments: list[Assignment] = field(default_factory=list)
    unplayable: list[Note] = field(default_factory=list)


@dataclass(frozen=True)
class PlayabilityStats:
    total_movement: int = 0  # フレット移動量の合計
    max_movement: int = 0  # 1回の移動の最大値
    position_shifts: int = 0  # 移動が POSITION_SHIFT_THRESHOLD を超えた回数
    open_ratio: float = 0.0  # 開放弦の割合（0.0〜1.0）


def playability_stats(assignments: list[Assignment]) -> PlayabilityStats:
    """割り当て結果の弾きやすさを測る（純粋関数）。

    開始時刻順に並べ、開放弦を除いた押弦の音どうしのフレット差を移動量とする
    （同時発音は平均フレットを1つの位置とみなす）。空入力でも例外にしない。
    """
    if not assignments:
        return PlayabilityStats()
    groups = _fretted_groups(assignments)
    open_count = sum(1 for a in assignments if a.fret == 0)
    positions = [sum(frets) / len(frets) for _, frets in _positions(groups)]
    moves = [abs(b - a) for a, b in zip(positions, positions[1:])]
    return PlayabilityStats(
        total_movement=round(sum(moves)),
        max_movement=round(max(moves, default=0)),
        position_shifts=sum(1 for m in moves if m > POSITION_SHIFT_THRESHOLD),
        open_ratio=open_count / len(assignments),
    )


def _fretted_groups(assignments: list[Assignment]) -> list[tuple[float, list[int]]]:
    """開始時刻順に同時発音でまとめ、(先頭の開始時刻, 押弦フレット一覧) を返す。開放弦のみのグループは空リスト。"""
    ordered = sorted(assignments, key=lambda a: (a.note.start, a.note.midi))
    groups: list[tuple[float, list[int]]] = []
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j].note.start - ordered[i].note.start <= CHORD_TOLERANCE:
            j += 1
        groups.append((ordered[i].note.start, [a.fret for a in ordered[i:j] if a.fret > 0]))
        i = j
    return groups


def _positions(groups: list[tuple[float, list[int]]]) -> list[tuple[float, list[int]]]:
    """押弦のあるグループだけに絞る。"""
    return [(start, frets) for start, frets in groups if frets]


@dataclass(frozen=True)
class HardPassage:
    start: float  # 該当箇所の開始時刻（秒）
    kind: str  # "shift"（大きなポジション移動）または "span"（和音のフレット幅が広い）
    amount: int  # 移動したフレット数、またはフレット幅


def find_hard_passages(
    assignments: list[Assignment],
    shift_threshold: int = HARD_SHIFT_THRESHOLD,
    max_span: int = HARD_CHORD_SPAN,
) -> list[HardPassage]:
    """弾きにくい箇所を探す（純粋関数）。

    移動が shift_threshold を「超えた」箇所と、同時発音のフレット幅が max_span を
    「超えた」箇所を、開始時刻順に返す。計算は playability_stats と同じ（開放弦は除く、
    和音は平均フレットを位置とみなす）。空・1音だけなら空リスト。
    """
    result: list[HardPassage] = []
    prev: float | None = None
    for start, frets in _positions(_fretted_groups(assignments)):
        span = max(frets) - min(frets)
        if span > max_span:
            result.append(HardPassage(start=start, kind="span", amount=span))
        pos = sum(frets) / len(frets)
        if prev is not None and abs(pos - prev) > shift_threshold:
            result.append(HardPassage(start=start, kind="shift", amount=round(abs(pos - prev))))
        prev = pos
    return result


def fold_to_range(
    notes: list[Note],
    tuning: tuple[int, ...] = STANDARD_TUNING,
    max_fret: int = DEFAULT_MAX_FRET,
) -> list[Note]:
    """弾ける音域の外にある音を、1オクターブずつ動かして音域に収める（純粋関数）。

    最低音は ``min(tuning)``、最高音は ``max(tuning) + max_fret``。
    音域内の音はそのまま返し、補正した音も開始時刻・長さは保つ。
    """
    if not tuning:
        raise ValueError("tuning が空です")
    low = min(tuning)
    high = max(tuning) + max_fret
    out: list[Note] = []
    for note in notes:
        midi = note.midi
        if midi < low:
            midi += 12 * -((midi - low) // 12)  # 切り上げ
        elif midi > high:
            midi -= 12 * -((high - midi) // 12)
        # 収まらない場合（音域が1オクターブ未満など）は元の音のまま残す
        if midi != note.midi and low <= midi <= high:
            note = replace(note, midi=midi)
        out.append(note)
    return out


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
    # 倍音や雑音で音が大量にあっても探索が重くならないよう、候補を絞る。
    # 長い音（強い音の代わり）、同じ長さなら低い音を優先する。
    # 絞り込みで外れた音は chosen に入らないので unplayable になる。
    limit = MAX_GROUP_CANDIDATES_PER_STRING * len(tuning)
    if len(playable) > limit:
        ranked = sorted(playable, key=lambda i: (-group[i].duration, group[i].midi, i))
        playable = sorted(ranked[:limit])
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
