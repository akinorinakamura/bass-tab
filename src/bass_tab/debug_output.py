"""--debug-dir 用：途中経過（分離音源・ノート・要約）を保存する。"""
from __future__ import annotations

import csv
import importlib
import shutil
from collections.abc import Sequence
from pathlib import Path

from .audio_input import DEBUG_FILE_NAMES
from .models import Note
from .transcribe import RawNote

_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_HEADER = ["start", "end", "midi", "name", "amplitude"]


def note_name(midi: int) -> str:
    return f"{_NAMES[midi % 12]}{midi // 12 - 1}"


def count_overlapping_pairs(notes: Sequence[Note]) -> int:
    """時間が重なるノートの組の数。"""
    ordered = sorted(notes, key=lambda n: n.start)
    count = 0
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            if b.start >= a.start + a.duration:
                break
            count += 1
    return count


def _write_csv(path: Path, rows: list[list]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(_HEADER)
        w.writerows(rows)


def write_notes_raw(path: Path, raw: Sequence[RawNote]) -> None:
    _write_csv(
        path,
        [
            [f"{n.start:.3f}", f"{n.end:.3f}", n.midi, note_name(n.midi), f"{n.amplitude:.3f}"]
            for n in raw
        ],
    )


def write_notes_clean(path: Path, notes: Sequence[Note]) -> None:
    """整理後のノート。強さは整理の過程で失われるため空欄にする。"""
    _write_csv(
        path,
        [
            [f"{n.start:.3f}", f"{n.start + n.duration:.3f}", n.midi, note_name(n.midi), ""]
            for n in notes
        ],
    )


def write_midi(path: Path, notes: Sequence[Note]) -> bool:
    """pretty_midi があればMIDIを書く。なければ False を返して何もしない。"""
    try:
        pm = importlib.import_module("pretty_midi")
    except ImportError:
        return False
    midi = pm.PrettyMIDI()
    inst = pm.Instrument(program=33)  # Electric Bass (finger)
    for n in notes:
        inst.notes.append(
            pm.Note(velocity=100, pitch=n.midi, start=n.start, end=n.start + n.duration)
        )
    midi.instruments.append(inst)
    midi.write(str(path))
    return True


def _prepare_debug_dir(debug_dir: Path) -> None:
    """書き込み直前に、debug_dir がシンボリックリンクでないことを再確認して作る。"""
    if debug_dir.is_symlink():
        raise OSError(f"デバッグ出力先がシンボリックリンクです: {debug_dir}")
    debug_dir.mkdir(exist_ok=True)
    for name in DEBUG_FILE_NAMES:
        if (debug_dir / name).is_symlink():
            raise OSError(f"デバッグ用ファイルの出力先がシンボリックリンクです: {debug_dir / name}")


def save_bass_wav(debug_dir: Path, bass_wav: Path) -> None:
    """分離したベース音源を、一時ディレクトリが消える前に debug_dir へコピーする。"""
    _prepare_debug_dir(debug_dir)
    shutil.copyfile(bass_wav, debug_dir / "bass.wav")


def write_debug_files(
    debug_dir: Path,
    *,
    raw: Sequence[RawNote],
    notes: Sequence[Note],
    bpm: float,
    offset: float,
    unplayable_count: int,
    silent_regions: Sequence[tuple[float, float]] = (),
) -> None:
    """debug_dir（検証済み）に途中経過を保存する。"""
    _prepare_debug_dir(debug_dir)
    write_notes_raw(debug_dir / "notes_raw.csv", raw)
    write_notes_clean(debug_dir / "notes_clean.csv", notes)
    midi_saved = write_midi(debug_dir / "notes.mid", notes)
    lines = [
        f"BPM: {bpm:g}",
        f"最初の拍の時刻（秒）: {offset:.3f}",
        f"生のノート数: {len(raw)}",
        f"整理後のノート数: {len(notes)}",
        f"同時に鳴っているノートの組の数: {count_overlapping_pairs(notes)}",
        f"割り当てできなかったノート数: {unplayable_count}",
    ]
    if silent_regions:
        lines.append("ベースなしと判定した区間（秒）:")
        lines.extend(f"  {s:.2f} - {e:.2f}" for s, e in silent_regions)
    else:
        lines.append("ベースなしと判定した区間: なし")
    if not midi_saved:
        lines.append("（pretty_midi が無いため notes.mid は保存していません）")
    (debug_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
