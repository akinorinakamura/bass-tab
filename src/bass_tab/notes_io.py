"""ノート列のJSON入出力（version: 1）。BPM・拍子・調弦・ノート配列をまとめて受け渡す形式。

標準ライブラリだけで検証し、不正な値は項目名つきの InputValidationError で報告する。
"""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .audio_input import InputValidationError
from .debug_output import MAX_NOTE_ROWS, MAX_NOTE_TIME_SEC
from .models import MAX_STRINGS, STANDARD_TUNING, Note

NOTES_JSON_VERSION = 1


@dataclass(frozen=True)
class NotesDocument:
    notes: list[Note]
    bpm: float
    beats_per_bar: int = 4
    beat_unit: int = 4
    tuning: tuple[int, ...] = STANDARD_TUNING


def notes_to_json_text(doc: NotesDocument) -> str:
    data = {
        "version": NOTES_JSON_VERSION,
        "bpm": doc.bpm,
        "time_signature": {"beats_per_bar": doc.beats_per_bar, "beat_unit": doc.beat_unit},
        "tuning": list(doc.tuning),
        "notes": [
            {"start": n.start, "duration": n.duration, "midi": n.midi, "confidence": n.confidence}
            for n in doc.notes
        ],
    }
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def write_notes_json(path: Path, doc: NotesDocument) -> None:
    path.write_text(notes_to_json_text(doc), encoding="utf-8")


def _err(field: str, reason: str) -> InputValidationError:
    return InputValidationError(f"ノートJSON {field}: {reason}")


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v: object) -> bool:
    """有限の数値か（巨大な整数など float に変換できない値は False）。"""
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def _require(obj: dict, key: str, field: str) -> object:
    if key not in obj:
        raise _err(field, "必須の項目がありません")
    return obj[key]


def _int_field(value: object, field: str, low: int, high: int) -> int:
    if not _is_int(value):
        raise _err(field, f"整数にしてください: {value!r}")
    if not low <= value <= high:  # type: ignore[operator]
        raise _err(field, f"{low}〜{high} の範囲にしてください: {value}")
    return value  # type: ignore[return-value]


def parse_notes_json(text: str) -> NotesDocument:
    """JSON文字列を検証して NotesDocument にする。不正なら InputValidationError。"""
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as e:
        raise InputValidationError(f"ノートJSONを解釈できません: {e}") from None
    if not isinstance(data, dict):
        raise _err("(全体)", "オブジェクトにしてください")
    version = _require(data, "version", "version")
    if not _is_int(version) or version != NOTES_JSON_VERSION:
        raise _err("version", f"未対応のバージョンです（対応: {NOTES_JSON_VERSION}）: {version!r}")

    bpm = _require(data, "bpm", "bpm")
    if not _is_number(bpm) or not math.isfinite(bpm) or bpm <= 0:  # type: ignore[arg-type]
        raise _err("bpm", f"正の数値にしてください: {bpm!r}")

    ts = _require(data, "time_signature", "time_signature")
    if not isinstance(ts, dict):
        raise _err("time_signature", "オブジェクトにしてください")
    beats_per_bar = _int_field(_require(ts, "beats_per_bar", "time_signature.beats_per_bar"),
                               "time_signature.beats_per_bar", 1, 64)
    beat_unit = _int_field(_require(ts, "beat_unit", "time_signature.beat_unit"),
                           "time_signature.beat_unit", 1, 64)

    raw_tuning = _require(data, "tuning", "tuning")
    if not isinstance(raw_tuning, list) or not raw_tuning:
        raise _err("tuning", "MIDI番号の空でない配列にしてください")
    if len(raw_tuning) > MAX_STRINGS:
        raise _err("tuning", f"弦は {MAX_STRINGS} 本までです")
    tuning = tuple(_int_field(m, f"tuning[{i}]", 0, 127) for i, m in enumerate(raw_tuning))
    if any(b <= a for a, b in zip(tuning, tuning[1:])):
        raise _err("tuning", "低い弦から高い弦の昇順にしてください")

    raw_notes = _require(data, "notes", "notes")
    if not isinstance(raw_notes, list):
        raise _err("notes", "配列にしてください")
    if len(raw_notes) > MAX_NOTE_ROWS:
        raise _err("notes", f"ノート数が多すぎます（上限 {MAX_NOTE_ROWS}）")
    notes: list[Note] = []
    for i, item in enumerate(raw_notes):
        prefix = f"notes[{i}]"
        if not isinstance(item, dict):
            raise _err(prefix, "オブジェクトにしてください")
        start = _require(item, "start", f"{prefix}.start")
        duration = _require(item, "duration", f"{prefix}.duration")
        for name, v in (("start", start), ("duration", duration)):
            if not _is_number(v) or not math.isfinite(v):  # type: ignore[arg-type]
                raise _err(f"{prefix}.{name}", f"有限の数値にしてください: {v!r}")
        if start < 0 or start > MAX_NOTE_TIME_SEC:  # type: ignore[operator]
            raise _err(f"{prefix}.start", f"0〜{MAX_NOTE_TIME_SEC} の範囲にしてください: {start!r}")
        if duration <= 0 or start + duration > MAX_NOTE_TIME_SEC:  # type: ignore[operator]
            raise _err(f"{prefix}.duration", f"正の値で、終了が {MAX_NOTE_TIME_SEC}秒以内にしてください: {duration!r}")
        midi = _int_field(_require(item, "midi", f"{prefix}.midi"), f"{prefix}.midi", 0, 127)
        confidence = item.get("confidence")
        if confidence is not None and (
            not _is_number(confidence) or not math.isfinite(confidence) or not 0 <= confidence <= 1
        ):
            raise _err(f"{prefix}.confidence", f"0〜1 の数値か null にしてください: {confidence!r}")
        notes.append(
            Note(
                start=float(start),  # type: ignore[arg-type]
                duration=float(duration),  # type: ignore[arg-type]
                midi=midi,
                confidence=None if confidence is None else float(confidence),
            )
        )
    notes.sort(key=lambda n: (n.start, n.midi))
    return NotesDocument(
        notes=notes, bpm=float(bpm), beats_per_bar=beats_per_bar, beat_unit=beat_unit, tuning=tuning  # type: ignore[arg-type]
    )


def read_notes_json(path: Path) -> NotesDocument:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise InputValidationError(f"ノートJSONを読めません: {e}") from None
    return parse_notes_json(text)


def notes_document(
    notes: Sequence[Note], bpm: float, beats_per_bar: int, beat_unit: int, tuning: tuple[int, ...]
) -> NotesDocument:
    return NotesDocument(list(notes), bpm, beats_per_bar, beat_unit, tuning)
