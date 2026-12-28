"""--debug-dir 用：途中経過（分離音源・ノート・要約）を保存する。"""
from __future__ import annotations

import csv
import heapq
import importlib
import json
import math
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from .audio_input import DEBUG_FILE_NAMES, InputValidationError, wav_duration_seconds
from .export import DEFAULT_GRID, note_bar_columns
from .models import STANDARD_TUNING, Note, note_name_to_midi
from .separate import MODEL_NAME
from .transcribe import RawNote

_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
MAX_NOTE_TIME_SEC = 6 * 3600  # ノートCSVで受け付ける時刻の上限（6時間）
MAX_NOTE_ROWS = 200_000  # ノートCSVで受け付ける行数の上限
MAX_NAME_MISMATCH_LINES = 10  # name と midi の食い違いを1行ずつ表示する上限
_HEADER = ["start", "end", "midi", "name", "amplitude", "confidence"]


# 要約の文言（標準エラーの要約と summary.txt で共有する）
LABEL_BPM = "BPM"
LABEL_NOTE_COUNT = "整理後のノート数"
LABEL_UNPLAYABLE = "割り当てできなかったノート数"
LABEL_RANGE = "音域（最低音〜最高音）"
LABEL_STRINGS = "使った弦"
BPM_AUTO = "自動検出"
BPM_MANUAL = "手動指定"
SUMMARY_TITLE = "--- 処理結果の要約 ---"
SUMMARY_NONE = "なし"
LABEL_TIME = "処理時間"
LABEL_TOTAL_TIME = "合計"
LABEL_STEM_REUSED = "分離をスキップ（保存済みのベース音源を再利用）"
STEM_META_NAME = "stem_meta.json"
STEM_META_VERSION = 2  # meta の項目を変えたら上げる。版が違う（旧形式を含む）meta は再利用しない


def note_name(midi: int) -> str:
    return f"{_NAMES[midi % 12]}{midi // 12 - 1}"


def format_timings(timings: dict[str, float]) -> str:
    """段階名→秒数の辞書を「分離 83.2秒 / 音程検出 12.1秒 / 合計 95.3秒」の1行にする。

    辞書の順に並べ、最後に合計を付ける。空なら空文字（実行しなかった段階は辞書に入れない）。
    """
    if not timings:
        return ""
    parts = [f"{name} {seconds:.1f}秒" for name, seconds in timings.items()]
    parts.append(f"{LABEL_TOTAL_TIME} {sum(timings.values()):.1f}秒")
    return " / ".join(parts)


def format_summary(
    *,
    note_count: int,
    unplayable_count: int,
    bpm: float,
    bpm_auto: bool,
    lowest_midi: int | None = None,
    highest_midi: int | None = None,
    string_range: tuple[int, int] | None = None,
    out_of_range_count: int = 0,
    octave_folded_count: int = 0,
    low_confidence_count: int = 0,
    octave_jump_fixed_count: int = 0,
    too_short_count: int = 0,
    overlap_trimmed_count: int = 0,
    quiet_removed_count: int = 0,
    timings: dict[str, float] | None = None,
    stem_reused: bool = False,
) -> str:
    """処理結果の要約（標準エラー用）。ノートが0件でも例外にせず文字列を返す。"""
    bpm_kind = BPM_AUTO if bpm_auto else BPM_MANUAL
    if lowest_midi is None or highest_midi is None:
        note_range = SUMMARY_NONE
    else:
        note_range = f"{note_name(lowest_midi)}〜{note_name(highest_midi)}"
    if string_range is None:
        strings = SUMMARY_NONE
    else:
        low, high = string_range
        strings = f"{low}弦" if low == high else f"{low}〜{high}弦"
    lines = [
        SUMMARY_TITLE,
        f"{LABEL_NOTE_COUNT}: {note_count}",
        f"{LABEL_UNPLAYABLE}: {unplayable_count}",
        f"{LABEL_BPM}: {bpm:g}（{bpm_kind}）",
        f"{LABEL_RANGE}: {note_range}",
        f"{LABEL_STRINGS}: {strings}",
    ]
    adjustments = []
    if out_of_range_count:
        adjustments.append(f"音域外で除外: {out_of_range_count}件")
    if octave_folded_count:
        adjustments.append(f"オクターブ補正: {octave_folded_count}件")
    if too_short_count:
        adjustments.append(f"短すぎて除外: {too_short_count}件")
    if low_confidence_count:
        adjustments.append(f"低信頼で除外: {low_confidence_count}件")
    if quiet_removed_count:
        adjustments.append(f"弱音で除外: {quiet_removed_count}件")
    if octave_jump_fixed_count:
        adjustments.append(f"孤立音のオクターブ補正: {octave_jump_fixed_count}件")
    if overlap_trimmed_count:
        adjustments.append(f"重なりを切り詰め: {overlap_trimmed_count}件")
    if adjustments:
        lines.append(" / ".join(adjustments))
    if timings:
        lines.append(f"{LABEL_TIME}: {format_timings(timings)}")
    if stem_reused:
        lines.append(LABEL_STEM_REUSED)
    return "\n".join(lines)


def count_overlapping_pairs(notes: Sequence[Note]) -> int:
    """時間が重なるノートの組の数（O(n log n)）。端点が接するだけなら重ならない。"""
    ends: list[float] = []  # いま鳴っているノートの終了時刻（最小ヒープ）
    count = 0
    for n in sorted(notes, key=lambda n: n.start):
        while ends and ends[0] <= n.start:
            heapq.heappop(ends)
        count += len(ends)
        heapq.heappush(ends, n.start + n.duration)
    return count


def _write_csv(path: Path, rows: list[list], header: list[str] = _HEADER) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_notes_raw(path: Path, raw: Sequence[RawNote]) -> None:
    _write_csv(
        path,
        [
            [
                f"{n.start:.3f}",
                f"{n.end:.3f}",
                n.midi,
                note_name(n.midi),
                f"{n.amplitude:.3f}",
                _format_confidence(n.confidence),
            ]
            for n in raw
        ],
    )


def _format_confidence(value: float | None) -> str:
    return "" if value is None else f"{value:.3f}"


def bars_and_beats(
    starts: Sequence[float],
    bpm: float,
    beats_per_bar: int = 4,
    beat_unit: int = 4,
    offset: float = 0.0,
    *,
    beats: Sequence[float] = (),
    beat_origin: int = 0,
    grid: int = DEFAULT_GRID,
    placed_starts: Sequence[float] | None = None,
    trimmed_bars: int = 0,
) -> list[tuple[int, float]]:
    """開始時刻（秒）→ （小節番号 1始まり, 小節内の拍位置 1始まり）。手直しの目印用（純粋関数）。

    TAB と同じ量子化（``grid``・``beats``・``beat_origin``）で求め、拍は beat_unit 分音符で数える。
    ``placed_starts`` は TAB に置くノートの開始時刻（負位置のずらし量の決定用。省略時は ``starts``）。
    ``trimmed_bars`` は --trim で先頭から除いた小節数。
    TAB の1小節目より前になる音（割り当てできない音だけがあり得る）は、1小節目の頭にする。
    """
    positions = note_bar_columns(
        list(starts),
        bpm,
        beats_per_bar,
        beat_unit,
        offset,
        list(beats),
        grid,
        None if placed_starts is None else list(placed_starts),
        beat_origin,
    )
    result = []
    for bar, column in positions:
        bar -= trimmed_bars
        result.append((bar, column * beat_unit / grid + 1) if bar >= 1 else (1, 1.0))
    return result


def write_notes_clean(
    path: Path,
    notes: Sequence[Note],
    *,
    bpm: float | None = None,
    beats_per_bar: int = 4,
    beat_unit: int = 4,
    offset: float = 0.0,
    beats: Sequence[float] = (),
    beat_origin: int = 0,
    grid: int = DEFAULT_GRID,
    placed_starts: Sequence[float] | None = None,
    trimmed_bars: int = 0,
) -> None:
    """整理後のノート。強さは整理の過程で失われるため空欄にする。

    ``bpm`` を渡すと、参考列 bar・beat（読み込み時は無視される）を末尾に付ける。
    残りの引数は bars_and_beats と同じ。
    """
    with_pos = bpm is not None and bpm > 0
    positions = (
        bars_and_beats(
            [n.start for n in notes],
            bpm,  # type: ignore[arg-type]
            beats_per_bar,
            beat_unit,
            offset,
            beats=beats,
            beat_origin=beat_origin,
            grid=grid,
            placed_starts=placed_starts,
            trimmed_bars=trimmed_bars,
        )
        if with_pos
        else []
    )
    rows = []
    for i, n in enumerate(notes):
        row = [
            f"{n.start:.3f}",
            _clean_end(n),
            n.midi,
            note_name(n.midi),
            "",
            _format_confidence(n.confidence),
        ]
        if with_pos:
            bar, beat = positions[i]
            row += [bar, f"{beat:.2f}"]
        rows.append(row)
    _write_csv(path, rows, _HEADER + ["bar", "beat"] if with_pos else _HEADER)


def _clean_end(n: Note) -> str:
    """終了時刻の文字列。丸めで start 以下になる微小ノートは 1ms 分だけ延ばし、読み込みで弾かれないようにする。"""
    start, end = f"{n.start:.3f}", f"{n.start + n.duration:.3f}"
    if float(end) <= float(start):
        end = f"{float(start) + 0.001:.3f}"
    return end


def _midi_from_name(name: str) -> int | None:
    """音名として読めれば MIDI 番号、読めなければ None。"""
    try:
        return note_name_to_midi(name)
    except ValueError:
        return None


def _warn_name_mismatches(shown: Sequence[str], total: int) -> None:
    """name と midi が食い違う行を標準エラーに出す（警告なので --quiet でも出す）。"""
    if not total:
        return
    lines = [
        f"警告: ノートCSVの name と midi が違う行が {total} 行あります。"
        "midi を使う（音を直すときは midi を直すか、midi を空欄にする）",
        *shown,
    ]
    if total > len(shown):
        lines.append(f"  ほか {total - len(shown)} 行")
    print("\n".join(lines), file=sys.stderr)


def read_notes_csv(path: Path) -> list[Note]:
    """write_notes_raw / write_notes_clean が書いたノートCSVを読む。

    必須の列は start, end, midi。不正な内容は InputValidationError（日本語メッセージ）。
    midi が空欄の行は name（音名）から音高を決める。name と midi が違う行は midi を使い、
    標準エラーに警告を出す。
    """
    mismatches: list[str] = []  # 表示する行だけを持つ
    mismatch_count = 0
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:  # Excel などが付ける BOM を許す
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise InputValidationError("ノートCSVが空です（1行目に start,end,midi のヘッダが必要です）")
            missing = [c for c in ("start", "end", "midi") if c not in reader.fieldnames]
            if missing:
                raise InputValidationError(f"ノートCSV 1行目: 必要な列がありません: {', '.join(missing)}")
            notes: list[Note] = []
            for row in reader:
                line_no = reader.line_num
                if len(notes) >= MAX_NOTE_ROWS:
                    raise InputValidationError(f"ノートCSVの行数が多すぎます（上限 {MAX_NOTE_ROWS}行）")

                def bad(reason: str, line_no: int = line_no) -> InputValidationError:
                    return InputValidationError(f"ノートCSV {line_no}行目: {reason}")

                if None in row or any(row[c] is None for c in ("start", "end", "midi")):
                    raise bad("列の数がヘッダと合いません")
                try:
                    start = float(row["start"])
                except ValueError:
                    raise bad(f"start の値が数値ではありません: {row['start']!r}") from None
                try:
                    end = float(row["end"])
                except ValueError:
                    raise bad(f"end の値が数値ではありません: {row['end']!r}") from None
                name = (row.get("name") or "").strip()
                name_midi = _midi_from_name(name) if name else None
                if row["midi"].strip():
                    try:
                        midi = int(row["midi"])
                    except ValueError:
                        raise bad(f"midi の値が整数ではありません: {row['midi']!r}") from None
                elif name_midi is not None:
                    midi = name_midi
                elif name:
                    raise bad(f"midi が空欄で、name が音名として読めません: {name!r}")
                else:
                    raise bad("midi と name がどちらも空欄です")
                if not (math.isfinite(start) and math.isfinite(end)):
                    raise bad("start/end が有限の数値ではありません")
                if start < 0 or end < 0:
                    raise bad("負の時刻があります")
                if start > MAX_NOTE_TIME_SEC or end > MAX_NOTE_TIME_SEC:
                    raise bad(f"時刻が大きすぎます（上限 {MAX_NOTE_TIME_SEC}秒）")
                if end <= start:
                    raise bad("end が start 以前です（start < end にしてください）")
                if midi < 0:
                    raise bad(f"midi が負の値です: {midi}")
                if midi > 127:
                    raise bad(f"midi が範囲外です（0〜127）: {midi}")
                confidence = None  # 列がない古いCSV・空欄は None
                raw_conf = (row.get("confidence") or "").strip()
                if raw_conf:
                    try:
                        confidence = float(raw_conf)
                    except ValueError:
                        confidence = math.nan
                    if not 0 <= confidence <= 1:  # nan もここで弾く
                        raise bad("confidence は 0〜1 の数値にしてください")
                if name_midi is not None and name_midi != midi:
                    mismatch_count += 1
                    if len(mismatches) < MAX_NAME_MISMATCH_LINES:
                        mismatches.append(
                            f"  {line_no}行目: name={name}（MIDI {name_midi}）、midi={midi}（{note_name(midi)}）"
                        )
                notes.append(Note(start=start, duration=end - start, midi=midi, confidence=confidence))
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        raise InputValidationError(f"ノートCSVを読めません: {e}") from None
    _warn_name_mismatches(mismatches, mismatch_count)
    return sorted(notes, key=lambda n: (n.start, n.midi))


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


def make_stem_meta(
    source: str | os.PathLike[str], start: float | None = None, end: float | None = None
) -> dict:
    """分離元の音源のサイズ・更新時刻・切り出し区間と、分離モデル名・meta の版。ステムを再利用してよいかの照合に使う。"""
    st = os.stat(source)
    return {
        "version": STEM_META_VERSION,
        "model": MODEL_NAME,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "start": start,
        "end": end,
    }


def has_tool_stem_meta(debug_dir: Path) -> bool:
    """debug_dir に、本ツールが書いた形式の stem_meta.json があるか（--reuse-stem の上書き許可の判定）。

    再利用できるかは問わないので、入力・モデル・版が違っていても True。
    """
    meta_path = debug_dir / STEM_META_NAME
    if meta_path.is_symlink() or not meta_path.is_file():
        return False
    try:
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(saved, dict)
        and {"size", "mtime_ns", "start", "end"} <= saved.keys()
        and isinstance(saved["size"], int)
        and isinstance(saved["mtime_ns"], int)
    )


def _convert_to_wav(source: Path, out: Path) -> None:
    """FLAC / OGG / MP3 を、モノラル 16bit PCM の WAV に変換する（少しずつ読み、全体はメモリに載せない）。

    モノラルにするのは、再入力のときにファイルサイズの上限を超えにくくするため。失敗は OSError。
    """
    try:
        soundfile = importlib.import_module("soundfile")

        class SequentialSoundFile(soundfile.SoundFile):
            def seekable(self) -> bool:  # 長さ不明のファイルは、読むたびのシークが失敗し得る
                return False

        with SequentialSoundFile(str(source)) as src:
            with soundfile.SoundFile(
                str(out), "w", samplerate=src.samplerate, channels=1, format="WAV", subtype="PCM_16"
            ) as dst:
                while len(block := src.read(65536, dtype="float32", always_2d=True)) > 0:
                    dst.write(block.mean(axis=1))
    except (ImportError, RuntimeError, ValueError, OSError) as e:
        out.unlink(missing_ok=True)  # 書きかけを残さない
        raise OSError(f"ベース音源をWAVに変換できません: {e}") from e


def save_bass_wav(debug_dir: Path, bass_wav: Path, meta: dict | None = None) -> None:
    """ベース音源を、一時ディレクトリが消える前に debug_dir へ WAV で保存する。meta があれば一緒に保存する。

    WAV はそのままコピーし、それ以外（--no-separate の FLAC / OGG / MP3 入力）は WAV に変換する。
    """
    _prepare_debug_dir(debug_dir)
    (debug_dir / STEM_META_NAME).unlink(missing_ok=True)  # bass.wav を差し替える間、古い meta を残さない
    out = debug_dir / "bass.wav"
    if Path(bass_wav).suffix.lower() == ".wav":
        shutil.copyfile(bass_wav, out)
    else:
        out.unlink(missing_ok=True)  # 入力へのハードリンクでも、入力を書き換えない
        _convert_to_wav(Path(bass_wav), out)
    if meta is not None:
        (debug_dir / STEM_META_NAME).write_text(json.dumps(meta), encoding="utf-8")


def find_reusable_stem(debug_dir: Path, meta: dict) -> tuple[Path | None, str | None]:
    """debug_dir に再利用できる分離済みステムがあれば (パス, None)、なければ (None, 理由)。"""
    stem = debug_dir / "bass.wav"
    meta_path = debug_dir / STEM_META_NAME
    if stem.is_symlink() or meta_path.is_symlink() or not stem.is_file():
        return None, "保存済みのベース音源（bass.wav）がありません"
    try:
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, f"{STEM_META_NAME} がない、または読めません"
    if not isinstance(saved, dict) or saved.get("version") != meta.get("version"):
        return None, f"{STEM_META_NAME} の形式が古い、または不明です"
    if saved.get("model") != meta.get("model"):
        return None, f"分離モデルが保存時（{saved.get('model')}）と違います（{meta.get('model')}）"
    if saved != meta:
        return None, "入力ファイル（サイズ・更新時刻・--start/--end）が保存時と違います"
    try:
        wav_duration_seconds(stem)
    except InputValidationError:
        return None, "保存済みのベース音源（bass.wav）が壊れています"
    return stem, None


def write_debug_files(
    debug_dir: Path,
    *,
    raw: Sequence[RawNote],
    notes: Sequence[Note],
    bpm: float,
    offset: float,
    unplayable_count: int,
    silent_regions: Sequence[tuple[float, float]] = (),
    timings: dict[str, float] | None = None,
    beats_per_bar: int = 4,
    beat_unit: int = 4,
    tuning: tuple[int, ...] = STANDARD_TUNING,
    beats: Sequence[float] = (),
    beat_origin: int = 0,
    grid: int = DEFAULT_GRID,
    placed_starts: Sequence[float] | None = None,
    trimmed_bars: int = 0,
) -> None:
    """debug_dir（検証済み）に途中経過を保存する。"""
    from .notes_io import NotesDocument, write_notes_json  # 循環importを避けるため遅延import

    _prepare_debug_dir(debug_dir)
    write_notes_raw(debug_dir / "notes_raw.csv", raw)
    write_notes_clean(
        debug_dir / "notes_clean.csv",
        notes,
        bpm=bpm,
        beats_per_bar=beats_per_bar,
        beat_unit=beat_unit,
        offset=offset,
        beats=beats,
        beat_origin=beat_origin,
        grid=grid,
        placed_starts=placed_starts,
        trimmed_bars=trimmed_bars,
    )
    write_notes_json(
        debug_dir / "notes_clean.json",
        NotesDocument(list(notes), bpm, beats_per_bar, beat_unit, tuning, offset, tuple(beats)),
    )
    midi_failed = False
    try:
        midi_saved = write_midi(debug_dir / "notes.mid", notes)
    except Exception as e:  # MIDIは補助出力。失敗しても本来の出力（TAB）を止めない
        print(f"警告: notes.mid を保存できませんでした: {e}", file=sys.stderr)
        midi_saved = False
        midi_failed = True
    lines = [
        f"{LABEL_BPM}: {bpm:g}",
        f"最初の拍の時刻（秒）: {offset:.3f}",
        f"生のノート数: {len(raw)}",
        f"{LABEL_NOTE_COUNT}: {len(notes)}",
        f"同時に鳴っているノートの組の数: {count_overlapping_pairs(notes)}",
        f"{LABEL_UNPLAYABLE}: {unplayable_count}",
    ]
    if silent_regions:
        lines.append("ベースなしと判定した区間（秒）:")
        lines.extend(f"  {s:.2f} - {e:.2f}" for s, e in silent_regions)
    else:
        lines.append("ベースなしと判定した区間: なし")
    if timings:
        lines.append(f"{LABEL_TIME}: {format_timings(timings)}")
    if midi_failed:
        lines.append("（notes.mid の保存に失敗しました）")
    elif not midi_saved:
        lines.append("（pretty_midi が無いため notes.mid は保存していません）")
    (debug_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
