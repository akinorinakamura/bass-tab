"""正解ノート列と検出ノート列を比べて精度を測る（純粋関数。モデルは使わない）。"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field

from .models import Note

DEFAULT_TOLERANCE_SEC = 0.05
_EPSILON = 1e-9  # 1.05 - 1.0 > 0.05 のような浮動小数の誤差で、境界ちょうどの音を落とさないため


@dataclass(frozen=True)
class Comparison:
    matched: int  # 時刻も音高も合っている
    octave_errors: int  # 時刻は合うが、オクターブ単位で音高が違う
    pitch_errors: int  # 時刻は合うが、その他の音高違い
    missed: int  # 正解にあるのに検出されていない
    extra: int  # 正解にないのに検出された
    # 件数の内訳。組は (正解の音, 検出の音)。件数だけを比べられるよう、同一性には使わない
    octave_pairs: tuple[tuple[Note, Note], ...] = field(default=(), compare=False)
    pitch_pairs: tuple[tuple[Note, Note], ...] = field(default=(), compare=False)
    missed_notes: tuple[Note, ...] = field(default=(), compare=False)
    extra_notes: tuple[Note, ...] = field(default=(), compare=False)

    @property
    def reference_count(self) -> int:
        return self.matched + self.octave_errors + self.pitch_errors + self.missed

    @property
    def detected_count(self) -> int:
        return self.matched + self.octave_errors + self.pitch_errors + self.extra

    @property
    def precision(self) -> float:
        """検出した音のうち正しい割合（0〜1）。"""
        return self._ratio(self.detected_count)

    @property
    def recall(self) -> float:
        """正解の音のうち正しく検出できた割合（0〜1）。"""
        return self._ratio(self.reference_count)

    def _ratio(self, total: int) -> float:
        if total:
            return self.matched / total
        # 両方0件なら一致（1.0）、片方だけ0件なら 0.0
        return 1.0 if self.reference_count == self.detected_count == 0 else 0.0


def _pair(
    reference: list[Note], detected: list[Note], key: Callable[[Note], Hashable], tolerance: float
) -> tuple[list[tuple[Note, Note]], list[Note], list[Note]]:
    """key が同じで開始時刻の差が tolerance 以内の音を1対1で対応づける。

    ((正解音, 検出音) の組, 余った正解音, 余った検出音) を返す。入力は開始時刻順であること。
    同じ key の中では、時刻順に早い音から対応づけると組の数が最大になる。
    """
    groups: dict[Hashable, tuple[list[Note], list[Note]]] = {}
    for side, notes in enumerate((reference, detected)):
        for note in notes:
            groups.setdefault(key(note), ([], []))[side].append(note)
    pairs: list[tuple[Note, Note]] = []
    rest_reference: list[Note] = []
    rest_detected: list[Note] = []
    for refs, dets in groups.values():
        i = j = 0
        while i < len(refs) and j < len(dets):
            diff = dets[j].start - refs[i].start
            if diff < -tolerance - _EPSILON:
                rest_detected.append(dets[j])
                j += 1
            elif diff > tolerance + _EPSILON:
                rest_reference.append(refs[i])
                i += 1
            else:
                pairs.append((refs[i], dets[j]))
                i += 1
                j += 1
        rest_reference.extend(refs[i:])
        rest_detected.extend(dets[j:])
    rest_reference.sort(key=lambda n: n.start)
    rest_detected.sort(key=lambda n: n.start)
    return pairs, rest_reference, rest_detected


def compare_notes(
    reference: Sequence[Note], detected: Sequence[Note], tolerance: float = DEFAULT_TOLERANCE_SEC
) -> Comparison:
    """開始時刻の差が tolerance（秒）以内の音を1対1で対応づけて、件数と内訳を返す。長さは比べない。

    和音や密な箇所で相手を取り違えないよう、同じ音高 → オクターブ違い → その他の順に対応づける。
    """
    refs = sorted(reference, key=lambda n: n.start)
    dets = sorted(detected, key=lambda n: n.start)
    matched, refs, dets = _pair(refs, dets, lambda n: n.midi, tolerance)
    octave, refs, dets = _pair(refs, dets, lambda n: n.midi % 12, tolerance)
    other, refs, dets = _pair(refs, dets, lambda n: None, tolerance)
    return Comparison(
        len(matched),
        len(octave),
        len(other),
        missed=len(refs),
        extra=len(dets),
        octave_pairs=tuple(octave),
        pitch_pairs=tuple(other),
        missed_notes=tuple(refs),
        extra_notes=tuple(dets),
    )
