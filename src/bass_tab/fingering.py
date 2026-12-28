"""ノート列 → 弦・フレットの割り当て（動的計画法）。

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
# 左手を動かさずに押さえられるフレット数（人差し指のフレットから数える）
HAND_SPAN = 4
# 手の位置を1フレット動かすコスト
SHIFT_COST = 20
# 弦を1本移るコスト（手の移動よりずっと小さくする）
STRING_CHANGE_COST = 2
# 押弦のフレット1つ分のコスト。低いポジションと開放弦を選びやすくする
FRET_HEIGHT_COST = 1
# 開放弦を1回使うコスト。大きくするほど開放弦を避ける
OPEN_STRING_COST = 0
# 1グループで探索対象にする音数の上限（弦数に対する倍率）
MAX_GROUP_CANDIDATES_PER_STRING = 2
# 1グループで残す割り当て候補（Viterbi の状態）の上限
MAX_OPTIONS_PER_GROUP = 12
# これを超えるフレット移動を「ポジション移動」として数える
POSITION_SHIFT_THRESHOLD = 5
# 警告（find_hard_passages）の既定値。実曲で見直しやすいよう定数にしてある
HARD_SHIFT_THRESHOLD = POSITION_SHIFT_THRESHOLD
HARD_CHORD_SPAN = MAX_CHORD_SPAN
# 押弦の音が途切れてからこの秒数以上あけば、手を移動する余裕があるとみなす
# （運指の割り当てで移動コストを数えず、大きな移動でも警告しない）
HARD_SHIFT_REST_SECONDS = 1.0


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
    positions = [sum(frets) / len(frets) for _, _, frets in _positions(groups)]
    moves = [abs(b - a) for a, b in zip(positions, positions[1:])]
    return PlayabilityStats(
        total_movement=round(sum(moves)),
        max_movement=round(max(moves, default=0)),
        position_shifts=sum(1 for m in moves if m > POSITION_SHIFT_THRESHOLD),
        open_ratio=open_count / len(assignments),
    )


def _fretted_groups(assignments: list[Assignment]) -> list[tuple[float, float, list[int]]]:
    """開始時刻順に同時発音でまとめ、(先頭の開始時刻, 押弦の終了時刻, 押弦フレット一覧) を返す。

    終了時刻は押弦している音のうち最も遅いもの。開放弦のみのグループはフレット一覧が空リスト。
    """
    ordered = sorted(assignments, key=lambda a: (a.note.start, a.note.midi))
    groups: list[tuple[float, float, list[int]]] = []
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j].note.start - ordered[i].note.start <= CHORD_TOLERANCE:
            j += 1
        fretted = [a for a in ordered[i:j] if a.fret > 0]
        end = max((a.note.start + a.note.duration for a in fretted), default=ordered[i].note.start)
        groups.append((ordered[i].note.start, end, [a.fret for a in fretted]))
        i = j
    return groups


def _positions(
    groups: list[tuple[float, float, list[int]]],
) -> list[tuple[float, float, list[int]]]:
    """押弦のあるグループだけに絞る。"""
    return [group for group in groups if group[2]]


def _is_rest(prev_end: float, start: float, rest_seconds: float) -> bool:
    """直前の押弦の終了から次の押弦の開始まで、rest_seconds 以上あくか。"""
    # 時刻の引き算の丸め誤差で、ちょうど rest_seconds の空きを取りこぼさないようにする
    return start - prev_end >= rest_seconds - 1e-6


@dataclass(frozen=True)
class HardPassage:
    start: float  # 該当箇所の開始時刻（秒）
    kind: str  # "shift"（大きなポジション移動）または "span"（和音のフレット幅が広い）
    amount: int  # 移動したフレット数、またはフレット幅


def find_hard_passages(
    assignments: list[Assignment],
    shift_threshold: int = HARD_SHIFT_THRESHOLD,
    max_span: int = HARD_CHORD_SPAN,
    rest_seconds: float = HARD_SHIFT_REST_SECONDS,
) -> list[HardPassage]:
    """弾きにくい箇所を探す（純粋関数）。

    移動が shift_threshold を「超えた」箇所と、同時発音のフレット幅が max_span を
    「超えた」箇所を、開始時刻順に返す。計算は playability_stats と同じ（開放弦は除く、
    和音は平均フレットを位置とみなす）。空・1音だけなら空リスト。
    ただし、直前の押弦音の終了から次の押弦音の開始まで rest_seconds 以上あく移動は数えない。
    """
    result: list[HardPassage] = []
    prev: float | None = None
    prev_end = 0.0
    for start, end, frets in _positions(_fretted_groups(assignments)):
        span = max(frets) - min(frets)
        if span > max_span:
            result.append(HardPassage(start=start, kind="span", amount=span))
        pos = sum(frets) / len(frets)
        rested = _is_rest(prev_end, start, rest_seconds)
        if prev is not None and not rested and abs(pos - prev) > shift_threshold:
            result.append(HardPassage(start=start, kind="shift", amount=round(abs(pos - prev))))
        prev = pos
        prev_end = end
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


def _cost(combo: tuple[tuple[int, int], ...]) -> tuple[int, int]:
    """combo 自体のコスト（直前の状態によらない分）。比較は先頭の値、同点ならフレット合計。"""
    frets = [f for _, f in combo]
    fretsum = sum(frets)
    return (FRET_HEIGHT_COST * fretsum + OPEN_STRING_COST * frets.count(0), fretsum)


def _mean_string(combo: tuple[tuple[int, int], ...]) -> float:
    return sum(s for s, _ in combo) / len(combo)


def _valid(combo: tuple[tuple[int, int], ...]) -> bool:
    strings = [s for s, _ in combo]
    if len(set(strings)) != len(strings):
        return False
    fretted = [f for _, f in combo if f > 0]
    return not fretted or max(fretted) - min(fretted) <= MAX_CHORD_SPAN


Option = dict[int, tuple[int, int]]  # {グループ内の音のindex: (弦, フレット)}


def _span(option: Option) -> int:
    """候補の押弦フレット幅（開放弦は除く）。"""
    fretted = [f for _, f in option.values() if f > 0]
    return max(fretted) - min(fretted) if fretted else 0


def _group_options(
    group: list[Note],
    tuning: tuple[int, ...],
    max_fret: int,
    max_span: int | None = None,
) -> list[Option]:
    """グループの割り当て候補を返す（Viterbi の状態）。

    ``max_span`` を指定すると、フレット幅がそれ以内の候補があればそれだけに絞る
    （1つもなければ絞らず、最小コストの候補をそのまま返す）。

    押さえられる音数が最大の組み合わせだけを列挙し、状態数が増えすぎないよう
    MAX_OPTIONS_PER_GROUP 個に枝刈りする。弾ける音がなければ空リスト。
    弦の重複はバックトラックの途中で枝刈りするので、探索量は弦数で抑えられる。
    """
    cands = [_candidates(n.midi, tuning, max_fret) for n in group]
    playable = [i for i, c in enumerate(cands) if c]
    # 倍音や雑音で音が大量にあっても探索が重くならないよう、候補を絞る。
    # 長い音（強い音の代わり）、同じ長さなら低い音を優先する。
    # 絞り込みで外れた音は選ばれないので unplayable になる。
    limit = MAX_GROUP_CANDIDATES_PER_STRING * len(tuning)
    if len(playable) > limit:
        ranked = sorted(playable, key=lambda i: (-group[i].duration, group[i].midi, i))
        playable = sorted(ranked[:limit])
    found: list[Option] = []
    best_size = [0]

    def search(pos: int, used: frozenset, picked: Option) -> None:
        if pos == len(playable):
            if picked and len(picked) >= best_size[0]:
                if len(picked) > best_size[0]:
                    best_size[0] = len(picked)
                    found.clear()
                found.append(dict(picked))
            return
        # 残りを全部採用しても現在の最良の音数に届かないなら打ち切る
        if len(picked) + len(playable) - pos < best_size[0]:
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
    if max_span is not None:
        narrow = [o for o in found if _span(o) <= max_span]
        if narrow:
            found = narrow
    found.sort(key=lambda o: _cost(tuple(o.values())))
    return found[:MAX_OPTIONS_PER_GROUP]


def _hand_positions(option: Option) -> list[int]:
    """候補を押さえられる手の位置（人差し指のフレット）の一覧。開放弦のみなら空。

    フレット幅が HAND_SPAN に収まらない和音は、一番低い押弦に人差し指を置く。
    """
    fretted = [f for _, f in option.values() if f > 0]
    if not fretted:
        return []
    high = min(fretted)
    low = max(1, max(fretted) - HAND_SPAN + 1)
    return list(range(low, high + 1)) if low <= high else [high]


# (累積コスト(コスト, フレット合計), 手の位置, 弦の位置, 直前の状態index, 候補index, 押弦の終了時刻)
_State = tuple[tuple[float, int], "int | None", "float | None", int, int, "float | None"]


def _viterbi(groups: list[list[Note]], options: list[list[Option]]) -> list[int]:
    """各グループの候補から、曲全体のコスト合計が最小になる並びを選ぶ。

    返り値は各グループで選んだ候補の index。options の各要素は空でないこと。
    groups は options と同じ順の同時発音グループ（時刻の参照に使う）。
    直前の押弦の終了から HARD_SHIFT_REST_SECONDS 以上あく場合は、手の移動を数えない。

    状態は (候補, 手の位置) で、開放弦のみの候補は直前の手の位置と押弦の終了時刻を
    引き継ぐ（この場合は終了時刻ごとに状態を分ける）。引き継ぐ終了時刻の種類は
    直前の押弦グループの候補の数以下なので、状態数は音数に比例する。
    """
    prev_states: list[_State] = [((0, 0), None, None, -1, -1, None)]
    history: list[list[_State]] = []
    for group, opts in zip(groups, options):
        cur: list[_State] = []
        for oi, opt in enumerate(opts):
            combo = tuple(opt.values())
            string = _mean_string(combo)
            own_cost, fretsum = _cost(combo)
            start = min(group[i].start for i in opt)
            end = max(
                (group[i].start + group[i].duration for i, (_, f) in opt.items() if f > 0),
                default=None,
            )
            hands: list[int | None] = list(_hand_positions(opt))
            carried = not hands
            if carried:
                hands = list(dict.fromkeys(state[1] for state in prev_states))
            for hand in hands:
                # 押弦の終了時刻ごとの最良の状態（押弦する候補では終了時刻は1つ）
                best: dict[float | None, _State] = {}
                for pi, (total, phand, pstring, _, _, pend) in enumerate(prev_states):
                    if carried and phand != hand:
                        continue
                    cost = own_cost
                    rested = pend is not None and _is_rest(pend, start, HARD_SHIFT_REST_SECONDS)
                    # まだ押弦していない（None）間と、休みの後は、手の移動を数えない
                    if hand is not None and phand is not None and not rested:
                        cost += SHIFT_COST * abs(hand - phand)
                    if pstring is not None:
                        cost += STRING_CHANGE_COST * abs(string - pstring)
                    acc = (total[0] + cost, total[1] + fretsum)
                    state_end = pend if carried else end
                    if state_end not in best or acc < best[state_end][0]:
                        best[state_end] = (acc, hand, string, pi, oi, state_end)
                # 後段の同点では、これまでどおり直前の状態が先のものが選ばれる順に並べる
                cur += sorted(best.values(), key=lambda state: (state[0], state[3]))
        history.append(cur)
        prev_states = cur
    k = min(range(len(prev_states)), key=lambda i: prev_states[i][0])
    picks: list[int] = []
    for states in reversed(history):
        picks.append(states[k][4])
        k = states[k][3]
    picks.reverse()
    return picks


def assign_fingering(
    notes: list[Note],
    tuning: tuple[int, ...] = STANDARD_TUNING,
    max_fret: int = DEFAULT_MAX_FRET,
    max_span: int | None = None,
) -> FingeringResult:
    """ノート列に弦・フレットを割り当てる。

    ``max_span``（任意）を指定すると、同時発音のフレット幅がそれ以内に収まる運指を優先する。
    収まる運指がない同時発音では、これまでどおり最小コストの運指を使う。

    左手の移動（HAND_SPAN フレットの範囲内は移動なし）、弦移動、押弦の高さのコストの
    合計が曲全体で最小になる候補を、動的計画法（Viterbi）で選ぶ。
    押弦の音が HARD_SHIFT_REST_SECONDS 以上途切れた後は、左手の移動を数えない。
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
    if max_span is not None and max_span < 1:
        raise ValueError("max_span は 1 以上にしてください")
    n_strings = len(tuning)
    result = FingeringResult()
    ordered = sorted(notes, key=lambda n: (n.start, n.midi))

    playable_groups: list[list[Note]] = []
    options: list[list[Option]] = []
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j].start - ordered[i].start <= CHORD_TOLERANCE:
            j += 1
        group = ordered[i:j]
        i = j
        opts = _group_options(group, tuning, max_fret, max_span)
        if opts:
            playable_groups.append(group)
            options.append(opts)
        else:
            result.unplayable += group

    for group, opts, pick in zip(playable_groups, options, _viterbi(playable_groups, options)):
        chosen = opts[pick]
        for idx, (s, f) in sorted(chosen.items()):
            result.assignments.append(Assignment(group[idx], n_strings - s, f))
        result.unplayable += [n for idx, n in enumerate(group) if idx not in chosen]
    result.unplayable.sort(key=lambda n: (n.start, n.midi))
    return result
