"""TAB出力（テキストTAB）。

量子化の方針（後の .gp 出力でも同じ方針を使うこと）:
- 1列 = 全音符を grid 分割した1つ分。既定の16では 16分音符（1拍 = 4列）。8 は8分音符、12 は3連（1拍 = 3列）。
  分割数 grid は to_text_tab / quantize_note の引数で指定する（許可する値は GRIDS。ここ1か所で決める）
- 音の開始時刻（秒）を、最初のビート時刻（offset）を起点に BPM から 16分音符単位に四捨五入して
  列に対応させる。ビート列（beat_times）があるときは、ビート間を線形に補間して位置を求める
  （BPM の誤差や揺れで、曲が進むほどずれるのを防ぐ）
- 音の長さは、終了時刻も同じ方法で列に直し、開始列との差（最低1列）を列数とする（quantize_note）。
  テキストTABでは show_duration=True のときだけ、2列以上の音に持続記号「=」を付ける
- 開始時刻の差が CHORD_TOLERANCE 以内の音は和音として同じ列に置く。差がそれを超える音が同じ列になるときは、
  和音に見えないよう後の音を次の列へ1つだけずらす。次の列も埋まっていれば省いて注記する（_resolve_columns）
"""

from __future__ import annotations

import bisect
import math
import statistics
import struct

from bass_tab.fingering import CHORD_TOLERANCE
from bass_tab.models import STANDARD_STRING_NAMES, STANDARD_TUNING, Assignment, Note, midi_to_note_name

# 弦番号は models.py の規約（1 = 最も高い弦）。弦名は高い弦から並べる
STRING_NAMES = list(reversed(STANDARD_STRING_NAMES))
DEFAULT_GRID = 16
GRIDS = (8, 12, 16)


def _validate_grid(grid: int) -> None:
    if grid not in GRIDS:
        raise ValueError("grid は " + ", ".join(map(str, GRIDS)) + " のどれかにしてください")


def check_time_signature_grid(beats_per_bar: int, beat_unit: int, grid: int) -> None:
    """拍子と grid の組み合わせが小節を等間隔の列に分けられるか検査する（CLI と to_text_tab で共有）。"""
    if beats_per_bar * grid % beat_unit != 0:
        usable = [g for g in GRIDS if beats_per_bar * g % beat_unit == 0]
        hint = "使える grid は " + ", ".join(map(str, usable)) if usable else "使える grid がありません"
        raise ValueError(f"拍子 {beats_per_bar}/{beat_unit} は grid {grid} では使えません。{hint}")


def _validate(bpm: float, beats_per_bar: int, beat_unit: int, max_width: int, grid: int = DEFAULT_GRID) -> None:
    if bpm <= 0:
        raise ValueError("bpm は正の数にしてください")
    if beats_per_bar <= 0 or beat_unit <= 0 or 16 % beat_unit != 0:
        raise ValueError("拍子が不正です（分母は 1,2,4,8,16）")
    if max_width <= 0:
        raise ValueError("max_width は正の整数にしてください")
    _validate_grid(grid)
    check_time_signature_grid(beats_per_bar, beat_unit, grid)


def _beat_position(t: float, beats: list[float], bpm: float) -> float:
    """時刻 t（秒）を、最初のビートを 0 とする拍位置（4分音符単位）に変換する。"""
    if t >= beats[-1] or len(beats) == 1:
        # 末尾の間隔は揺れやすいので、全ビート間隔の中央値で外挿する
        intervals = [b - a for a, b in zip(beats, beats[1:]) if b > a]
        last_interval = statistics.median(intervals) if intervals else 60.0 / bpm
        return (len(beats) - 1) + (t - beats[-1]) / last_interval
    if t < beats[0]:
        return (t - beats[0]) * bpm / 60.0
    i = bisect.bisect_right(beats, t) - 1
    return i + (t - beats[i]) / (beats[i + 1] - beats[i])


def _time_at_step(step: int, bpm: float, offset: float, beats: list[float], grid: int, beat_origin: int) -> float:
    """列番号 → 時刻（秒）。quantize_note（_beat_position）の逆の計算。"""
    quarters = step / (grid / 4)
    if not beats:
        return offset + quarters * 60.0 / bpm
    position = quarters + beat_origin
    last = len(beats) - 1
    if position >= last:
        intervals = [b - a for a, b in zip(beats, beats[1:]) if b > a]
        interval = statistics.median(intervals) if intervals else 60.0 / bpm
        return beats[-1] + (position - last) * interval
    if position < 0:
        return beats[0] + position * 60.0 / bpm
    i = int(position)
    return beats[i] + (position - i) * (beats[i + 1] - beats[i])


def _format_time(seconds: float) -> str:
    """秒を m:ss にする（秒未満は切り捨て。負の値は 0:00）。"""
    # 検出ビートや浮動小数の僅かな手前ずれで1秒前の表示にならないよう、0.05秒の余裕を足す
    minutes, secs = divmod(int(max(seconds, 0.0) + 0.05), 60)
    return f"{minutes}:{secs:02d}"


def _steps_per_beat(beats_per_bar: int, beat_unit: int, grid: int) -> int:
    """1拍が何列か。割り切れないときは 0（区切りを出さない）。

    6/8・9/8・12/8 のような複合拍子は、8分音符3つを1拍とする。
    """
    group = 3 if beat_unit == 8 and beats_per_bar > 3 and beats_per_bar % 3 == 0 else 1
    if grid * group % beat_unit != 0:
        return 0
    return grid * group // beat_unit


MAX_BARS = 20_000  # TAB 1曲あたりの小節数の上限（メモリ暴走の防止）


def quantize_note(
    start: float,
    duration: float,
    bpm: float,
    offset: float = 0.0,
    beat_times: list[float] | None = None,
    grid: int = DEFAULT_GRID,
    beat_origin: int = 0,
) -> tuple[int, int]:
    """音の開始時刻・長さ（秒）を (開始列, 列数) に量子化する（純粋関数）。

    開始列・終了列は 16分音符単位に四捨五入する。列数は最低 1（0秒や極端に短い音も 1 列）。
    小節をまたぐ音もそのまま列数で表す（小節への振り分けは呼び出し側）。
    ``beat_times`` が空でなければ ``offset`` の代わりにビート列を基準にする。
    ``beat_origin`` は列0（小節頭）にするビートの番号（ビート列があるときだけ使う）。
    """
    if bpm <= 0:
        raise ValueError("bpm は正の数にしてください")
    _validate_grid(grid)
    steps_per_quarter = grid / 4
    beats = list(beat_times or [])
    duration = max(duration, 0.0)

    def pos(t: float) -> int:
        if beats:
            return round((_beat_position(t, beats, bpm) - beat_origin) * steps_per_quarter)
        return round((t - offset) / (60.0 / bpm / steps_per_quarter))

    first = pos(start)
    return first, max(1, pos(start + duration) - first)


def _clean_timing(offset: float, beat_times: list[float] | None) -> tuple[float, list[float]]:
    """不正な offset・ビート列を捨てて使える値にする（to_text_tab と小節番号計算で共有）。"""
    if not math.isfinite(offset) or offset < 0:
        offset = 0.0
    beats = list(beat_times or [])
    if any(not math.isfinite(b) for b in beats) or any(b <= a for a, b in zip(beats, beats[1:])):
        beats = []
    return offset, beats


def _negative_shift(steps: list[int], steps_per_bar: int) -> int:
    """最初のビートより前の音があるとき、全体をずらす列数（小節の整数倍）。なければ 0。"""
    min_step = min(steps, default=0)
    if min_step < 0:
        return -(min_step // steps_per_bar) * steps_per_bar
    return 0


def _resolve_columns(starts: list[float], steps: list[int]) -> list[tuple[int, bool]]:
    """量子化した列を、別のタイミングの音が同じ列に並ばないように直す（純粋関数）。

    ``starts``（秒）と ``steps``（量子化した列）は同じ並び。戻り値も同じ並びの (列, 省くか)。
    開始時刻の差が CHORD_TOLERANCE 以内の音は和音として、最初の音の列にまとめる。
    列が先の音で埋まっていれば次の列へずらす。次の列に別の音があれば、他の音は動かさずに省く。
    """
    groups: list[list[int]] = []
    for i in sorted(range(len(starts)), key=lambda i: starts[i]):
        # 1e-9 は浮動小数の誤差（1.02 - 1.0 > 0.02 など）を吸収するため
        if groups and starts[i] - starts[groups[-1][0]] <= CHORD_TOLERANCE + 1e-9:
            groups[-1].append(i)
        else:
            groups.append([i])
    natural = {steps[group[0]] for group in groups}
    used: set[int] = set()
    result = [(0, False)] * len(starts)
    for group in groups:
        column = steps[group[0]]
        omitted = False
        if column in used:
            if column + 1 in used or column + 1 in natural:
                omitted = True
            else:
                column += 1
        if not omitted:
            used.add(column)
        for i in group:
            result[i] = (column, omitted)
    return result


def note_bar_numbers(
    starts: list[float],
    bpm: float,
    beats_per_bar: int = 4,
    beat_unit: int = 4,
    offset: float = 0.0,
    beat_times: list[float] | None = None,
    grid: int = DEFAULT_GRID,
    all_starts: list[float] | None = None,
    beat_origin: int = 0,
) -> list[int]:
    """ノート開始時刻（秒）→ TAB 上の小節番号（1始まり）。to_text_tab と同じ量子化・列のずらしを使う（純粋関数）。

    ``all_starts`` は TAB に置かれる全ノートの開始時刻（ずらし方の決定用。省略時は ``starts``）。
    """
    positions = note_bar_columns(
        starts, bpm, beats_per_bar, beat_unit, offset, beat_times, grid, all_starts, beat_origin
    )
    return [bar for bar, _ in positions]


def note_bar_columns(
    starts: list[float],
    bpm: float,
    beats_per_bar: int = 4,
    beat_unit: int = 4,
    offset: float = 0.0,
    beat_times: list[float] | None = None,
    grid: int = DEFAULT_GRID,
    all_starts: list[float] | None = None,
    beat_origin: int = 0,
) -> list[tuple[int, int]]:
    """ノート開始時刻（秒）→ TAB 上の（小節番号 1始まり, 小節内の列 0始まり）。引数は note_bar_numbers と同じ。"""
    _validate(bpm, beats_per_bar, beat_unit, 1, grid)
    offset, beats = _clean_timing(offset, beat_times)
    steps_per_bar = beats_per_bar * grid // beat_unit

    def step(t: float) -> int:
        return quantize_note(t, 0.0, bpm, offset, beats, grid, beat_origin)[0]

    placed_starts = starts if all_starts is None else all_starts
    steps = [step(t) for t in placed_starts]
    shift = _negative_shift(steps, steps_per_bar)
    columns = {t: column for t, (column, _) in zip(placed_starts, _resolve_columns(placed_starts, steps))}
    positions = (divmod(columns.get(t, step(t)) + shift, steps_per_bar) for t in starts)
    return [(bar_index + 1, column) for bar_index, column in positions]


def count_leading_empty_bars(
    starts: list[float],
    bpm: float,
    beats_per_bar: int = 4,
    beat_unit: int = 4,
    offset: float = 0.0,
    beat_times: list[float] | None = None,
    grid: int = DEFAULT_GRID,
    beat_origin: int = 0,
) -> int:
    """TAB の先頭にある、ノートのない小節の数（純粋関数。ノートが0件なら 0）。"""
    if not starts:
        return 0
    bars = note_bar_numbers(
        starts, bpm, beats_per_bar, beat_unit, offset, beat_times, grid, beat_origin=beat_origin
    )
    return min(bars) - 1


def format_header(
    bpm: float,
    beats_per_bar: int = 4,
    beat_unit: int = 4,
    tuning: tuple[int, ...] | None = None,
    bpm_auto: bool = False,
    transpose: int = 0,
    bpm_manual: bool = False,
) -> str:
    """TAB の先頭に付ける1行のコメント（純粋関数）。調弦は低い弦から順に固定。

    ``transpose`` が 0 以外のときだけ、移調量（半音）を添える。

    ``bpm_auto`` が True のときだけ、自動検出の注記を添える。
    ``bpm_manual`` が True のときは、BPM の直後に「（指定）」を添える。
    """
    names = " ".join(midi_to_note_name(m) for m in (tuning if tuning is not None else STANDARD_TUNING))
    bpm_note = "（指定）" if bpm_manual else ""
    line = f"# BPM: {bpm:g}{bpm_note} / 拍子: {beats_per_bar}/{beat_unit} / 調弦: {names}"
    if transpose:
        line += f" / 移調: {transpose:+d}半音"
    if bpm_auto:
        line += "（自動検出。倍・半分に見える場合は --bpm で指定）"
    return line


def to_text_tab(
    assignments: list[Assignment],
    unplayable: list[Note] | None = None,
    bpm: float = 120.0,
    beats_per_bar: int = 4,
    beat_unit: int = 4,
    max_width: int = 80,
    string_names: list[str] | None = None,
    offset: float = 0.0,
    beat_times: list[float] | None = None,
    tuning: tuple[int, ...] | None = None,
    bpm_auto: bool = False,
    show_duration: bool = False,
    grid: int = DEFAULT_GRID,
    transpose: int = 0,
    bpm_manual: bool = False,
    trim_bars: int = 0,
    collapse_rests: bool = True,
    beat_origin: int = 0,
    timestamps: bool = False,
    time_origin: float = 0.0,
) -> str:
    """割り当て結果を ASCII TAB（高い弦から順）に変換する。先頭に「#」のヘッダ行（BPM・拍子・調弦）を付ける。

    ``tuning`` は低い弦から順の開放弦 MIDI 番号（ヘッダ表示用。省略時は標準4弦）。
    ``bpm_auto`` は BPM を自動検出したかどうか（ヘッダの注記に使う）。

    ``assignments`` / ``unplayable`` は ``assign_fingering`` の結果をそのまま渡せる。
    ``string_names`` は高い弦から順（string=1 が先頭）。
    ``offset`` は最初のビート時刻（秒）。``beat_times`` は検出したビート時刻（秒、昇順）で、
    あれば ``offset`` の代わりにこれを基準に量子化する。
    ``beat_origin`` は1小節目の頭にするビートの番号（``beat_times`` があるときだけ使う）。
    ``show_duration`` が True のとき、2列以上の長さの音の後ろに「=」を付ける
    （同じ弦の次の音の手前まで。False なら従来と同じ出力）。
    ``grid`` は量子化の細かさ（全音符の分割数。8・12・16。既定 16）。
    ``trim_bars`` は先頭から取り除く空小節の数（0 なら従来どおり。ノートがある小節までを上限に丸める）。
    ``collapse_rests`` が True のとき、2小節以上続く空小節を「(N小節休み)」の1行にまとめる
    （小節番号は元のまま）。前の小節から音が伸びている小節と、割当不可の音がある小節は空とみなさない。
    ``timestamps`` が True のとき、各段の小節番号行の上に、その段の先頭小節の時刻（m:ss）を付ける
    （分割した小節の続きの段と、休みの行には付けない）。``time_origin`` は表示する時刻に足す秒数
    （区間を切り出したときの、元の音源での開始位置）。
    開始時刻の差が CHORD_TOLERANCE を超える音が同じ列になるときは後の音を次の列に置き、
    次の列も埋まっていれば「同じ列に収まらず省いた音」として末尾に出す。
    音のない拍の頭の列は、先頭の「-」が「.」になる（6/8 などの複合拍子は付点4分ごと）。
    末尾の一覧は「小節 N（秒）: 音名」の形式。小節番号は TAB 本体と同じ基準で、1小節目より前は 1 とする。
    """
    _validate(bpm, beats_per_bar, beat_unit, max_width, grid)
    offset, beats = _clean_timing(offset, beat_times)
    names = string_names or STRING_NAMES
    steps_per_bar = beats_per_bar * grid // beat_unit

    placed: list[tuple[int, Assignment]] = []
    lengths: dict[int, int] = {}  # id(Assignment) → 列数
    skipped: list[Note] = list(unplayable or [])
    for a in assignments:
        if not 1 <= a.string <= len(names) or a.fret < 0:
            skipped.append(a.note)
        else:
            first, length = quantize_note(a.note.start, a.note.duration, bpm, offset, beats, grid, beat_origin)
            lengths[id(a)] = length
            placed.append((first, a))

    # 別のタイミングの音が和音に見えないよう列を直す。収まらない音は黙って消さず注記に回す
    resolved = _resolve_columns([a.note.start for _, a in placed], [s for s, _ in placed])
    # 省いた音は（音, ずらし・トリム前の列）で持つ（末尾の一覧の小節番号に使う）
    crowded: list[tuple[Note, int]] = [(a.note, c) for (_, a), (c, omitted) in zip(placed, resolved) if omitted]
    # 小節単位のずらし量は、省く音も含めて決める（note_bar_columns と同じ）
    natural_steps = [s for s, _ in placed]
    placed = [(column, a) for (_, a), (column, omitted) in zip(placed, resolved) if not omitted]

    # 最初のビートより前の音（負の位置）は、潰さずに小節単位で全体をずらして先頭に小節を足す
    # （小節内の拍位置を保つため、ずらす量は小節の整数倍にする）
    shift = _negative_shift(natural_steps, steps_per_bar)
    if shift:
        placed = [(s + shift, a) for s, a in placed]

    removed_steps = 0  # --trim で先頭から実際に除いた列数（時刻の逆算に使う）
    if trim_bars > 0 and placed:
        trim_bars = min(trim_bars, min(s for s, _ in placed) // steps_per_bar)
        removed_steps = trim_bars * steps_per_bar
        placed = [(s - trim_bars * steps_per_bar, a) for s, a in placed]

    # 和音の中で同じ(弦, 位置)になった音は先の1音だけ残し、残りは省いた音の欄に回す
    occupied: set[tuple[int, int]] = set()
    kept: list[tuple[int, Assignment]] = []
    for s, a in placed:
        if (a.string, s) in occupied:
            crowded.append((a.note, s - shift + removed_steps))
        else:
            occupied.add((a.string, s))
            kept.append((s, a))
    placed = kept

    # 持続の終わり（排他）。同じ弦の次の音の開始列を超えない
    ends: dict[int, int] = {}
    if show_duration:
        by_string: dict[int, list[int]] = {}
        for s, a in placed:
            by_string.setdefault(a.string, []).append(s)
        for v in by_string.values():
            v.sort()
        for s, a in placed:
            starts = by_string[a.string]
            i = bisect.bisect_right(starts, s)
            limit = starts[i] if i < len(starts) else s + lengths[id(a)]
            ends[id(a)] = min(s + lengths[id(a)], limit)

    total_steps = max(max((s for s, _ in placed), default=0) + 1, max(ends.values(), default=0))
    n_bars = (total_steps + steps_per_bar - 1) // steps_per_bar
    if n_bars > MAX_BARS:
        raise ValueError(f"小節数が多すぎます（{n_bars}小節、上限 {MAX_BARS}小節）")
    digits = max((len(str(a.fret)) for _, a in placed), default=1)
    cell = digits + 1  # 隣接する音が連結して読めないよう1文字の余白を持つ

    # bars[bar][string] = 文字列
    # 拍の頭の空き列は、先頭の「-」を「.」にして拍の区切りを示す（列幅・行長は変えない）
    beat_steps = _steps_per_beat(beats_per_bar, beat_unit, grid)
    blank = ["-" * cell] * steps_per_bar
    if beat_steps:
        mark = "." + "-" * (cell - 1)
        blank = [mark if c % beat_steps == 0 else "-" * cell for c in range(steps_per_bar)]
    cells = [[list(blank) for _ in names] for _ in range(n_bars)]
    start_fret = {(a.string, s): a.fret for s, a in placed}
    for step, a in placed:
        bar, col = divmod(step, steps_per_bar)
        end = ends.get(id(a), step + 1)
        cells[bar][a.string - 1][col] = str(a.fret).ljust(cell, "=" if end > step + 1 else "-")
        for k in range(step + 1, end):
            b2, c2 = divmod(k, steps_per_bar)
            cells[b2][a.string - 1][c2] = "=" * cell
        # 持続の直後に同じ弦・同じフレットの音が続くときは、連打と分かるよう持続の最後に区切り「-」を入れる
        if end > step + 1 and start_fret.get((a.string, end)) == a.fret:
            b2, c2 = divmod(end - 1, steps_per_bar)
            cells[b2][a.string - 1][c2] = "=" * (cell - 1) + "-"
    bar_texts = [["".join(row) + "|" for row in bar] for bar in cells]

    # 小節単位で折り返し（先頭の "X|" 分の幅を含める）
    prefix = max(len(s) for s in names) + 1
    # 1小節だけで幅を超える場合は、列の途中で分割し、続きがある断片の末尾を「>」にする
    # （幅が狭すぎて1列も入らない場合のみ、1列を最低単位として幅を超える）
    # 各断片は (小節番号の表示, 弦ごとの文字列)
    Piece = tuple[str, list[str]]
    pieces_of_bars: list[list[Piece]] = []
    max_cols = max((max_width - prefix - 1) // cell, 1)
    for i, bt in enumerate(bar_texts):
        if len(bt[0]) + prefix <= max_width or steps_per_bar <= max_cols:
            pieces_of_bars.append([(str(i + 1), bt)])
            continue
        chunks: list[Piece] = []
        for c0 in range(0, steps_per_bar, max_cols):
            c1 = min(c0 + max_cols, steps_per_bar)
            last = c1 == steps_per_bar
            texts = ["".join(cells[i][s][c0:c1]) + ("|" if last else ">") for s in range(len(names))]
            chunks.append((str(i + 1) if c0 == 0 else "", texts))
        pieces_of_bars.append(chunks)

    # まとめてよい空小節。「=」を表示しない設定でも、音が伸びている小節は休みにしない
    empty_bars: set[int] = set()
    if collapse_rests:
        empty_bars = set(range(n_bars))
        sounding = [(s, lengths[id(a)]) for s, a in placed]
        for n in skipped + [n for n, _ in crowded]:
            first, length = quantize_note(n.start, n.duration, bpm, offset, beats, grid, beat_origin)
            sounding.append((first + shift - max(trim_bars, 0) * steps_per_bar, length))
        for first, length in sounding:
            last_bar = min((first + length - 1) // steps_per_bar, n_bars - 1)
            empty_bars.difference_update(range(max(first // steps_per_bar, 0), last_bar + 1))

    # 要素は、1行に並べる小節の断片のリストか、まとめた休みの行（文字列）
    lines_of_pieces: list[list[Piece] | str] = []
    cur: list[Piece] = []
    width = prefix
    i = 0
    while i < len(pieces_of_bars):
        rest_end = i
        while rest_end in empty_bars:
            rest_end += 1
        if rest_end - i >= 2:
            if cur:
                lines_of_pieces.append(cur)
            lines_of_pieces.append(f"({rest_end - i}小節休み)")
            cur, width = [], prefix
            i = rest_end
            continue
        pieces = pieces_of_bars[i]
        i += 1
        if len(pieces) > 1:
            # 分割する小節は、前の行を閉じて断片ごとに1行を使う
            if cur:
                lines_of_pieces.append(cur)
            lines_of_pieces.extend([p] for p in pieces)
            cur, width = [], prefix
            continue
        w = len(pieces[0][1][0])
        if cur and width + w > max_width:
            lines_of_pieces.append(cur)
            cur, width = [], prefix
        cur.append(pieces[0])
        width += w
    if cur or not lines_of_pieces:
        lines_of_pieces.append(cur)

    out: list[str] = [format_header(bpm, beats_per_bar, beat_unit, tuning, bpm_auto, transpose, bpm_manual)]
    for group in lines_of_pieces:
        if isinstance(group, str):
            out.extend([group, ""])
            continue
        # 小節番号行（1始まり）。各小節の先頭の列の上に置く。次の番号と重ならないよう小節幅に収める
        number_line = " " * prefix
        # 分割した小節の続きの断片は番号が空なので、時刻も付けない
        if timestamps and group and group[0][0]:
            first_step = (int(group[0][0]) - 1) * steps_per_bar + removed_steps - shift
            seconds = time_origin + _time_at_step(first_step, bpm, offset, beats, grid, beat_origin)
            time_line = " " * prefix + _format_time(seconds)
            if len(time_line) <= max_width:
                out.append(time_line)
        for label, texts in group:
            w = len(texts[0])
            number_line += label[: w - 1].ljust(w)
        out.append(number_line.rstrip())
        for s in range(len(names)):
            out.append(names[s].ljust(prefix - 1) + "|" + "".join(texts[s] for _, texts in group))
        out.append("")

    def listed(note: Note, step: int) -> str:
        # step はずらし・トリム前の列。TAB の1小節目より前になる音は「小節 1」にする
        bar = max((step + shift - removed_steps) // steps_per_bar, 0) + 1
        return f"#   小節 {bar}（{note.start:.2f}秒）: {midi_to_note_name(note.midi)}"

    if skipped:
        out.append("# 割当不可の音:")
        for n in sorted(skipped, key=lambda x: x.start):
            step, _ = quantize_note(n.start, n.duration, bpm, offset, beats, grid, beat_origin)
            out.append(listed(n, step))
    if crowded:
        out.append("# 同じ列に収まらず省いた音（--grid や --bpm を確認してください）:")
        for n, step in sorted(crowded, key=lambda x: x[0].start):
            out.append(listed(n, step))
    return "\n".join(out).rstrip("\n") + "\n"


MIDI_TICKS_PER_QUARTER = 480
MIDI_VELOCITY = 100


def _vlq(value: int) -> bytes:
    """MIDI の可変長数値。"""
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


def to_midi_bytes(
    notes: list[Note], bpm: float, offset: float = 0.0, beats_per_bar: int = 4, beat_unit: int = 4
) -> bytes:
    """ノート列を標準MIDI（SMF format 0、1トラック）のバイト列にする（純粋関数、依存なし）。

    テンポは ``bpm`` の一定値。時刻（秒）は ``bpm`` で tick に直す（分解能 480 tick/4分音符）。
    ``offset`` は最初のビートの時刻（秒）。to_text_tab と同じく、この時刻が tick 0（小節頭）になる。
    最初のビートより前の音があるときは、全体を小節（``beats_per_bar``/``beat_unit``）の整数倍だけ後ろにずらす。
    同じ高さのノートが重なるときは、先のノートの終了を次の開始までに切り詰める。
    ノートが0件なら ValueError。
    """
    _validate(bpm, beats_per_bar, beat_unit, 1, DEFAULT_GRID)
    if not (math.isfinite(bpm) and bpm > 0):
        raise ValueError("bpm は正の数にしてください")
    if not math.isfinite(offset):
        raise ValueError("offset は有限の数にしてください")
    if not notes:
        raise ValueError("MIDIに書き出すノートがありません")
    tick_per_sec = bpm / 60.0 * MIDI_TICKS_PER_QUARTER
    for n in notes:
        if not 0 <= n.midi <= 127:
            raise ValueError(f"MIDIノート番号が範囲外です: {n.midi}")
    # ずらすかどうかはTABと同じ（16分音符に量子化した列が負か）で決め、小節の整数倍だけ全体を後ろにずらす
    steps_per_bar = beats_per_bar * DEFAULT_GRID // beat_unit
    shift_steps = _negative_shift(
        [quantize_note(n.start, 0.0, bpm, offset, None, DEFAULT_GRID)[0] for n in notes], steps_per_bar
    )
    shift = shift_steps * MIDI_TICKS_PER_QUARTER * 4 // DEFAULT_GRID
    spans: list[list[int]] = []  # [on, off, ノート番号]
    for n in notes:
        raw_on = round((n.start - offset) * tick_per_sec) + shift
        on = max(0, raw_on)  # ずらし不要と判定された僅かな前倒しは tick 0 に切り詰める
        off = max(on + 1, round((n.start - offset + max(n.duration, 0.0)) * tick_per_sec) + shift)
        spans.append([on, off, n.midi])
    # 同じ高さの重なりは、先のノートの終了を次の開始までに切り詰める（後のノートが途中で切れないように）
    by_midi: dict[int, list[list[int]]] = {}
    for sp in spans:
        by_midi.setdefault(sp[2], []).append(sp)
    for group in by_midi.values():
        group.sort(key=lambda sp: sp[0])
        for cur, nxt in zip(group, group[1:]):
            if cur[1] > nxt[0]:
                cur[1] = max(cur[0] + 1, nxt[0])
    events: list[tuple[int, int, int]] = []  # (tick, 0=off / 1=on, ノート番号)。同tickはoffが先
    for on, off, midi in spans:
        events.append((on, 1, midi))
        events.append((off, 0, midi))
    events.sort()
    track = bytearray()
    track += _vlq(0) + b"\xff\x51\x03" + round(60_000_000 / bpm).to_bytes(3, "big")
    prev = 0
    for tick, kind, midi in events:
        track += _vlq(tick - prev) + bytes([0x90 if kind else 0x80, midi, MIDI_VELOCITY if kind else 0])
        prev = tick
    track += _vlq(0) + b"\xff\x2f\x00"
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, MIDI_TICKS_PER_QUARTER)
    return header + b"MTrk" + struct.pack(">I", len(track)) + bytes(track)
