"""コマンドラインの入口。検証 → 分離 → 音程検出 → 割り当て → TAB出力 をつなぐ。"""
import argparse
import contextlib
import copy
from dataclasses import dataclass, field, replace
from pathlib import Path
import math
import os
import re
import signal
import sys
import threading
import time

from . import __version__
from .audio_load import clear_cache as clear_audio_cache
from .activity import drop_notes_in_silence, find_silent_regions, measure_rms
from .audio_input import (
    DEBUG_FILE_NAMES,
    DEFAULT_MAX_DURATION_SEC,
    DEFAULT_MAX_SIZE_BYTES,
    InputValidationError,
    MissingSoundFileError,
    SEGMENT_EXTENSIONS,
    TooLongError,
    audio_duration_seconds,
    check_duration,
    low_volume_warning,
    trimmed_wav,
    validate_audio_path,
    validate_debug_dir,
    validate_notes_path,
    validate_output_path,
    write_output_atomic,
)
from .config import ConfigError, load_settings
from .evaluate import DEFAULT_TOLERANCE_SEC, Comparison, compare_notes
from .grid_check import suggest_grid
from .debug_output import (
    MAX_NOTE_TIME_SEC,
    find_reusable_stem,
    format_summary,
    has_tool_stem_meta,
    make_stem_meta,
    read_notes_csv,
    save_bass_wav,
    write_debug_files,
)
from .notes_io import read_notes_json
from .export import (
    DEFAULT_GRID,
    GRIDS,
    check_time_signature_grid,
    count_leading_empty_bars,
    note_bar_numbers,
    to_midi_bytes,
    to_text_tab,
)
from .fingering import assign_fingering, find_hard_passages
from .models import (
    DEFAULT_MAX_FRET,
    STANDARD_TUNING,
    STRING_COUNT_PRESETS,
    TUNING_PRESETS,
    midi_to_note_name,
    parse_tuning,
    string_names_for,
)
from .mono_trim import trim_overlaps
from .octave_fix import fix_isolated_octave_jumps
from .quality import (
    PROBLEM_OUT_OF_RANGE,
    PROBLEM_SHIFT,
    PROBLEM_UNPRESSABLE,
    compute_quality,
    drop_quiet_notes,
    find_playability_problems,
    format_quality_warning,
)
from .separate import SeparationError, separated_bass
from .tempo import MAX_BPM, MIN_BPM, apply_first_beat, check_tempo, detect_tempo, estimate_downbeat, format_tempo_warning, is_valid_bpm
from .transcribe import (
    DEFAULT_ENGINE,
    DEFAULT_MIN_DURATION,
    ENGINES,
    TranscribeStats,
    TranscriptionError,
    MAX_TRANSPOSE,
    _fold,
    drop_low_confidence,
    transcribe,
    transpose_notes,
)

BATCH_FORMATS = ("txt", "mid")

MIN_WIDTH = 20  # --width の下限。1小節がこれより長いときは、小節を単独の行にして出す（to_text_tab の挙動）
DEFAULT_WIDTH = 80

TIME_SIGNATURE_UNITS = (1, 2, 4, 8, 16)  # export.py の制約に合わせる

EXIT_UNEXPECTED = 1
EXIT_USAGE = 2  # 使い方の誤り（オプションの値・組み合わせ）
EXIT_INPUT_FILE = 3  # 入力ファイルの問題（存在しない・形式・サイズ・中身が不正）
EXIT_OUTPUT_DEST = 4  # 出力先の問題（既にある・書き込めない）
EXIT_PROCESSING_FAILED = 5  # 処理中の失敗（分離・音程検出・MIDI化）
EXIT_DOCTOR_MISSING = 6  # doctor: 必須の依存が足りない
EXIT_VERIFY_PROBLEMS = 7  # verify: 弾けない音・大きな移動が見つかった
EXIT_INTERRUPTED = 130  # Ctrl+C（128 + SIGINT）

MESSAGE_INTERRUPTED = "中断しました"

# 例外に変換して後片付けを通すシグナル。SIGHUP は Windows にはない
TERMINATION_SIGNAL_NAMES = ("SIGTERM", "SIGHUP")

# 進捗メッセージ（標準エラー出力に出す。文言はここにまとめる）
PROGRESS_VALIDATE_START = "[1/6] 入力を検証しています..."
PROGRESS_VALIDATE_DONE = "[1/6] 入力の検証が完了しました"
PROGRESS_SEPARATE_START = "[2/6] ベースを分離しています（数分かかることがあります）..."
PROGRESS_SEPARATE_DONE = "[2/6] ベースの分離が完了しました"
PROGRESS_SEPARATE_SKIPPED = "[2/6] 分離をスキップします（保存済みのベース音源を再利用）"
PROGRESS_TRANSCRIBE_START = "[3/6] 音程を検出しています..."
PROGRESS_TRANSCRIBE_DONE = "[3/6] 音程の検出が完了しました"
PROGRESS_TEMPO_START = "[4/6] BPMを検出しています..."
PROGRESS_TEMPO_DONE = "[4/6] BPMの検出が完了しました"
PROGRESS_FINGERING_START = "[5/6] 弦とフレットを割り当てています..."
PROGRESS_FINGERING_DONE = "[5/6] 弦とフレットの割り当てが完了しました"
PROGRESS_OUTPUT_START = "[6/6] TAB譜を出力しています..."
PROGRESS_OUTPUT_DONE = "[6/6] TAB譜の出力が完了しました"

# 処理時間の内訳に使う段階名
STAGE_SEPARATE = "分離"
STAGE_TRANSCRIBE = "音程検出"
STAGE_TEMPO = "BPM"
STAGE_FINGERING = "運指"

_clock = time.perf_counter  # テストで差し替えられるように、呼ぶ時に参照する

HARD_PASSAGE_MAX_BARS = 10  # 警告に並べる小節番号の上限

VERIFY_OK = "問題なし（ノート {count} 件）"
VERIFY_FOUND = "問題が {count} 件見つかりました"
VERIFY_LINE = "  小節 {bar}（{start:.2f}秒）: {detail}"
VERIFY_DETAILS = {
    PROBLEM_OUT_OF_RANGE: "フレット範囲外の音 {name}（MIDI {midi}）",
    PROBLEM_UNPRESSABLE: "同時に押さえられない音 {name}（MIDI {midi}）",
    PROBLEM_SHIFT: "大きなポジション移動（約 {amount} フレット）",
}

COMPARE_REPORT = """正解 {reference} 件 / 検出 {detected} 件（許容差 {tolerance_ms:g}ms）
  一致: {matched} 件
  オクターブ違い: {octave} 件
  その他の音程違い: {pitch} 件
  見逃し: {missed} 件
  余分: {extra} 件
適合率: {precision:.1%}
再現率: {recall:.1%}"""
COMPARE_DETAILS_HEADER = "違いの一覧（開始時刻順）:"
COMPARE_DETAILS_NONE = "違いはありません"
COMPARE_LINE_OCTAVE = "  {start:.2f}秒 オクターブ違い: 正解 {reference} / 検出 {detected}"
COMPARE_LINE_PITCH = "  {start:.2f}秒 その他の音程違い: 正解 {reference} / 検出 {detected}"
COMPARE_LINE_MISSED = "  {start:.2f}秒 見逃し: 正解 {reference}"
COMPARE_LINE_EXTRA = "  {start:.2f}秒 余分: 検出 {detected}"

WARNING_UNKNOWN_DURATION = (
    "警告: 音源の長さを調べられないため、再生時間の上限は検査していません（soundfile が必要です）"
)

WARNING_NO_NOTES = (
    "警告: ノートが1つも見つかりませんでした。空のTAB譜を出力します。"
    "無音・音域外の音源、またはベースの分離に失敗した可能性があります"
)


def _positive_finite_float(text: str) -> float:
    """argparse の type 用。有限の正の数だけを受け付ける。"""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"数値で指定してください: {text!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"0 より大きい有限の数で指定してください: {text!r}")
    return value


def _bpm_float(text: str) -> float:
    """argparse の type 用。MIN_BPM〜MAX_BPM の数だけを受け付ける（nan は不可）。"""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"数値で指定してください: {text!r}") from None
    if not is_valid_bpm(value):
        raise argparse.ArgumentTypeError(f"{MIN_BPM:g}〜{MAX_BPM:g} の範囲で指定してください: {text!r}")
    return value


MAX_SIZE_MB_LIMIT =1024 * 1024  # 1TB。これを超える指定は非現実的として拒否する


def _max_size_mb(text: str) -> float:
    """argparse の type 用。正の有限の数で、上限（1TB）以下のMB数だけを受け付ける。"""
    value = _positive_finite_float(text)
    if value > MAX_SIZE_MB_LIMIT:
        raise argparse.ArgumentTypeError(
            f"大きすぎます。{MAX_SIZE_MB_LIMIT} MB（1TB）以下で指定してください: {text!r}"
        )
    return value


def _non_negative_finite_float(text: str) -> float:
    """argparse の type 用。0 以上の有限の数だけを受け付ける。"""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"数値で指定してください: {text!r}") from None
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"0 以上の有限の数（秒）で指定してください: {text!r}")
    return value


def _first_beat_float(text: str) -> float:
    """argparse の type 用。0 以上、ノートの時刻の上限以下の秒数だけを受け付ける。"""
    value = _non_negative_finite_float(text)
    if value > MAX_NOTE_TIME_SEC:
        raise argparse.ArgumentTypeError(f"{MAX_NOTE_TIME_SEC} 秒以下で指定してください: {text!r}")
    return value


MAX_MIN_NOTE_MS = 2000.0  # これを超える最小ノート長は、ほぼ全ての音が消えるので拒否する


def _min_note_ms(text: str) -> float:
    """argparse の type 用。0 より大きく MAX_MIN_NOTE_MS 以下の有限の数（ミリ秒）だけを受け付ける。"""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"数値で指定してください: {text!r}") from None
    if not math.isfinite(value) or value <= 0 or value > MAX_MIN_NOTE_MS:
        raise argparse.ArgumentTypeError(
            f"0 より大きく {MAX_MIN_NOTE_MS:g} 以下の数（ミリ秒）で指定してください: {text!r}"
        )
    return value


def _width_int(text: str) -> int:
    """argparse の type 用。MIN_WIDTH 以上の整数だけを受け付ける。"""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"整数で指定してください: {text!r}") from None
    if value < MIN_WIDTH:
        raise argparse.ArgumentTypeError(f"{MIN_WIDTH} 以上の整数で指定してください: {text!r}")
    return value


def _max_fret_int(text: str) -> int:
    """argparse の type 用。0〜DEFAULT_MAX_FRET の整数だけを受け付ける。"""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"整数で指定してください: {text!r}") from None
    if not 0 <= value <= DEFAULT_MAX_FRET:
        raise argparse.ArgumentTypeError(f"0〜{DEFAULT_MAX_FRET} の整数で指定してください: {text!r}")
    return value


def _max_span_int(text: str) -> int:
    """argparse の type 用。1〜DEFAULT_MAX_FRET の整数だけを受け付ける。"""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"整数で指定してください: {text!r}") from None
    if not 1 <= value <= DEFAULT_MAX_FRET:
        raise argparse.ArgumentTypeError(f"1〜{DEFAULT_MAX_FRET} の整数で指定してください: {text!r}")
    return value


def _transpose_int(text: str) -> int:
    """argparse の type 用。-MAX_TRANSPOSE〜MAX_TRANSPOSE の整数だけを受け付ける。"""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"整数で指定してください: {text!r}") from None
    if abs(value) > MAX_TRANSPOSE:
        raise argparse.ArgumentTypeError(f"-{MAX_TRANSPOSE}〜{MAX_TRANSPOSE} の整数で指定してください: {text!r}")
    return value


def _unit_interval_float(text: str) -> float:
    """argparse の type 用。0〜1 の有限の数だけを受け付ける（nan は不可）。"""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"数値で指定してください: {text!r}") from None
    if not (math.isfinite(value) and 0 <= value <= 1):
        raise argparse.ArgumentTypeError(f"0〜1 の数で指定してください: {text!r}")
    return value


def parse_time_signature(text: str) -> tuple[int, int]:
    """「3/4」形式の拍子を (拍数, 分母) にする。不正な値は ValueError。"""
    match = re.fullmatch(r"(\d{1,2})/(\d{1,2})", text.strip())
    if match is None:
        raise ValueError(f"「3/4」の形式で指定してください: {text!r}")
    beats_per_bar, beat_unit = int(match.group(1)), int(match.group(2))
    if beats_per_bar < 1:
        raise ValueError(f"拍数は 1 以上にしてください: {text!r}")
    if beat_unit not in TIME_SIGNATURE_UNITS:
        choices = ", ".join(map(str, TIME_SIGNATURE_UNITS))
        raise ValueError(f"分母は {choices} のどれかにしてください: {text!r}")
    return beats_per_bar, beat_unit


def format_hard_passages(
    passages,
    bpm: float,
    offset: float,
    beats_per_bar: int,
    beat_unit: int,
    beat_times: list[float] | None = None,
    grid: int = DEFAULT_GRID,
    all_starts: list[float] | None = None,
    trimmed_bars: int = 0,
    beat_origin: int = 0,
) -> str:
    """弾きにくい箇所の警告文を作る。該当なしなら空文字。小節番号は TAB 本体と同じ量子化で求める。

    ``trimmed_bars`` は --trim で先頭から除いた小節数（TAB の小節番号に合わせて引く）。
    """
    if not passages:
        return ""
    bars = sorted(
        set(
            n - trimmed_bars
            for n in note_bar_numbers(
                [p.start for p in passages],
                bpm,
                beats_per_bar,
                beat_unit,
                offset,
                beat_times,
                grid,
                all_starts,
                beat_origin,
            )
        )
    )
    shown = ", ".join(map(str, bars[:HARD_PASSAGE_MAX_BARS]))
    if len(bars) > HARD_PASSAGE_MAX_BARS:
        shown += ", ..."
    return (
        f"警告: 弾きにくい可能性がある箇所が {len(passages)} 件あります（小節の目安: {shown}）。"
        "--fold-octave や --tuning を試すと楽になることがあります"
    )


def _make_progress(quiet: bool):
    """進捗を標準エラー出力に出す関数を返す。quiet のときは何も出さない。"""

    def progress(message: str) -> None:
        if not quiet:
            print(message, file=sys.stderr)

    return progress


def _make_notify(quiet: bool):
    """検出処理からのメッセージを標準エラー出力に出す関数を返す。

    情報メッセージは quiet のとき出さない。警告（warning=True）は quiet でも出す。
    """

    def notify(message: str, warning: bool = False) -> None:
        if warning or not quiet:
            print(message, file=sys.stderr)

    return notify


class _Terminated(BaseException):
    """終了シグナルを受けた。途中の except Exception に捕まらないよう BaseException にする。"""

    def __init__(self, signum: int):
        super().__init__(signum)
        self.signum = signum


@contextlib.contextmanager
def _termination_signals():
    """ブロック内で受けた SIGTERM / SIGHUP を _Terminated にする。抜けるときに元のハンドラへ戻す。

    無視されているシグナル（nohup の SIGHUP など）は上書きしない。
    ハンドラはメインスレッドでしか登録できないので、それ以外では何もしない。
    """
    received = False
    previous = {}

    def handler(signum, frame):
        nonlocal received
        if not received:  # 2回目以降は無視して、後片付けを中断させない
            received = True
            raise _Terminated(signum)

    try:
        if threading.current_thread() is threading.main_thread():
            for name in TERMINATION_SIGNAL_NAMES:
                signum = getattr(signal, name, None)
                if signum is None:
                    continue
                current = signal.getsignal(signum)
                # None は Python 以外が登録したハンドラ。元に戻せないので触らない
                if current is None or current == signal.SIG_IGN:
                    continue
                previous[signum] = current
                signal.signal(signum, handler)
        yield
    finally:
        for signum, old_handler in previous.items():
            signal.signal(signum, old_handler)


def main(argv: list[str] | None = None) -> int:
    # 区間の切り出しで作る一時ファイルは、成功・失敗とも with を抜ける時に削除される
    try:
        with _termination_signals(), contextlib.ExitStack() as stack:
            return _run(argv, stack)
    except _Terminated as e:
        # SIGTERM / SIGHUP。一時ファイルは削除済み。端末が閉じた後は書けないことがある
        with contextlib.suppress(OSError):
            print(MESSAGE_INTERRUPTED, file=sys.stderr)
        return 128 + e.signum
    except KeyboardInterrupt:
        # Ctrl+C。with と各処理の finally で一時ファイルは削除済み。トレースバックは出さない
        print(MESSAGE_INTERRUPTED, file=sys.stderr)
        return EXIT_INTERRUPTED
    except Exception as e:  # 想定外の例外でもトレースバックは出さない
        print(f"エラー: 予期しない問題が起きました: {e}", file=sys.stderr)
        return EXIT_UNEXPECTED


def _separate_and_transcribe(
    work_input,
    config,
    tuning_kwargs,
    fold_kwargs,
    debug_dir,
    max_size,
    progress,
    raw_notes,
    silent_regions,
    timings,
    stem_meta=None,
    reused_out=None,
):
    """分離 → 音程検出 → 無音除去。成功時は (ノート列, 0)、失敗時は (None, 終了コード)。

    --reuse-stem で再利用できたときは分離を行わず、reused_out（リスト）に True を入れる。
    """
    try:
        reused_stem = None
        if config.reuse_stem and debug_dir is not None and stem_meta is not None and not config.no_separate:
            reused_stem, reason = find_reusable_stem(debug_dir, stem_meta)
            if reused_stem is None:
                print(f"警告: 保存済みのベース音源を再利用できないため、通常どおり分離します（{reason}）", file=sys.stderr)
        # 一時ファイルは with を抜ける時（成功・失敗とも）に削除される
        if config.no_separate:
            bass_source = contextlib.nullcontext(work_input)  # 入力をそのままベース単体として扱う
        elif reused_stem is not None:
            progress(PROGRESS_SEPARATE_SKIPPED)
            bass_source = contextlib.nullcontext(reused_stem)
            if reused_out is not None:
                reused_out.append(True)
        else:
            progress(PROGRESS_SEPARATE_START)
            separate_started = _clock()
            bass_source = separated_bass(work_input, max_size_bytes=max_size)
        with bass_source as bass_wav:
            if not config.no_separate and reused_stem is None:
                timings[STAGE_SEPARATE] = _clock() - separate_started
                progress(PROGRESS_SEPARATE_DONE)
            try:
                progress(PROGRESS_TRANSCRIBE_START)
                transcribe_started = _clock()
                # 分離ステムは自前の出力（入力より大きくなりうる）なのでサイズ上限は掛けない
                if debug_dir is None:
                    notes = transcribe(
                        bass_wav, max_size_bytes=sys.maxsize, engine=config.engine, **tuning_kwargs, **fold_kwargs
                    )
                else:
                    if reused_stem is None:
                        try:
                            # 一時ディレクトリが消える前に退避（--no-separate のときは meta を付けない）
                            save_bass_wav(debug_dir, bass_wav, None if config.no_separate else stem_meta)
                        except OSError as e:
                            print(f"エラー: デバッグ用ファイルを書き込めません: {e}", file=sys.stderr)
                            return None, EXIT_OUTPUT_DEST
                    notes = transcribe(
                        bass_wav,
                        max_size_bytes=sys.maxsize,
                        raw_out=raw_notes,
                        engine=config.engine,
                        **tuning_kwargs,
                        **fold_kwargs,
                    )
                try:
                    rms, hop_seconds = measure_rms(bass_wav)
                    regions = find_silent_regions(rms, hop_seconds)
                    notes = drop_notes_in_silence(notes, regions)
                    silent_regions.extend(regions)
                except Exception as e:  # 音量を測れなくても、ゲート無しで続行する
                    print(
                        f"警告: ベースの音量を測定できず、無音区間の除去を省略しました: {e}",
                        file=sys.stderr,
                    )
                clear_audio_cache()  # ステムの波形は音量測定までで用済み
                timings[STAGE_TRANSCRIBE] = _clock() - transcribe_started
                progress(PROGRESS_TRANSCRIBE_DONE)
            except (TranscriptionError, InputValidationError) as e:
                print(f"エラー: 音程検出に失敗しました: {e}", file=sys.stderr)
                return None, EXIT_PROCESSING_FAILED
    except SeparationError as e:
        print(f"エラー: 音源分離に失敗しました: {e}", file=sys.stderr)
        return None, EXIT_PROCESSING_FAILED
    except InputValidationError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return None, EXIT_INPUT_FILE
    except Exception as e:
        print(f"エラー: 音源の処理中に予期しない問題が起きました: {e}", file=sys.stderr)
        return None, EXIT_UNEXPECTED
    return notes, 0


class _Exit(Exception):
    """処理を打ち切って終了コードを返す。メッセージは投げる前に標準エラー出力へ出しておく。"""

    def __init__(self, code: int):
        super().__init__(code)
        self.code = code


def _fail(message: str, code: int = EXIT_USAGE) -> _Exit:
    """「エラー: ...」を標準エラー出力に出し、打ち切り用の例外を返す（raise _fail(...) の形で使う）。"""
    print(f"エラー: {message}", file=sys.stderr)
    return _Exit(code)


@dataclass(frozen=True)
class PipelineConfig:
    """分離から TAB 生成までの設定。argparse に依存しないので、CLI 以外（API 等）からも使える。"""

    beats_per_bar: int = 4
    beat_unit: int = 4
    grid: int = DEFAULT_GRID
    width: int = DEFAULT_WIDTH
    bpm: float | None = None  # None = 自動検出
    first_beat: float | None = None  # 1小節目の頭の時刻（秒）。None = 指定なし
    offset: float = 0.0  # bpm を指定するときの起点（秒）。ノートJSONの保存値
    beat_times: tuple[float, ...] = ()  # bpm を指定するときのビート列。ノートJSONの保存値
    engine: str = DEFAULT_ENGINE
    min_confidence: float = 0.0
    min_velocity_ratio: float | None = None  # None = 音量では除かない
    min_note_ms: float | None = None  # None = 既定（DEFAULT_MIN_DURATION）
    tuning: tuple | None = None  # None = 標準4弦
    max_fret: int | None = None
    max_span: int | None = None  # None = 同時発音の幅を制限しない
    transpose: int = 0
    fold_octave: bool = False
    octave_fix: bool = True  # False のとき、孤立音のオクターブ補正をしない（ノート入力では常にしない）
    no_separate: bool = False
    trim: bool = False  # True のとき、最初のノートより前の空小節をTABから除く
    collapse_rests: bool = True  # False のとき、続く空小節もまとめず全小節をTABに出す
    mono: bool = False  # True のとき、重なるノートを後続の開始で切り詰める
    reuse_stem: bool = False  # --debug-dir の保存済みベース音源を、元の音源が同じときだけ再利用する
    max_size: int = DEFAULT_MAX_SIZE_BYTES
    max_duration: float = DEFAULT_MAX_DURATION_SEC  # 再生時間の上限（秒）。区間指定時は切り出し後の長さ
    midi_output: bool = False  # True のとき、TAB の代わりに MIDI バイト列を作る
    quiet: bool = False
    timestamps: bool = False  # True のとき、テキストTABの各段に時刻を付ける
    start_sec: float = 0.0  # 区間の切り出し位置（秒）。時刻表示を元の音源の時刻にするために使う
    show_duration: bool = False  # True のとき、テキストTABの2列以上の音の後ろに「=」を付ける


@dataclass
class PipelineResult:
    output: "str | bytes"  # TAB テキスト（midi_output のときは MIDI バイト列）
    notes: list
    fingering: object
    bpm: float
    offset: float
    beats: list
    stats: TranscribeStats
    low_confidence_count: int
    octave_jump_fixed: int
    raw_notes: list = field(default_factory=list)
    silent_regions: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    stem_reused: bool = False
    trimmed_bars: int = 0  # --trim で除いた先頭の空小節の数
    overlap_trimmed: int = 0  # --mono で切り詰めたノートの数
    quiet_removed_count: int = 0  # --min-velocity-ratio で除いたノートの数
    beat_origin: int = 0  # 1小節目の頭にしたビートの番号（--first-beat の指定、または推定）
    debug_error: OSError | None = None  # デバッグ用ファイルの書き込み失敗。出力は続け、呼び出し側が知らせる


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bass-tab", description="音源（WAV / FLAC / OGG / MP3）からベースのTAB譜を作る")
    parser.add_argument(
        "input",
        nargs="*",
        help="入力の音源ファイル（WAV / FLAC / OGG / MP3）。複数指定すると、-o に指定したディレクトリへ入力ごとに書き出す",
    )
    parser.add_argument(
        "--from-notes",
        metavar="PATH",
        help="--debug-dir が保存したノートCSV/JSON（notes_clean.csv / notes_clean.json 等）から、分離・検出を飛ばしてTABだけ作る。--bpm が必須",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="出力ファイルのパス（省略時は標準出力）。拡張子が .mid / .midi ならTABではなくMIDIを書く。"
        "入力を複数指定したときは、存在する出力ディレクトリ（必須）",
    )
    parser.add_argument(
        "--format",
        choices=BATCH_FORMATS,
        default="txt",
        help="入力を複数指定したときの出力形式（既定: %(default)s。txt は 入力名.txt、mid は 入力名.mid）",
    )
    parser.add_argument("--force", action="store_true", help="既存の出力ファイルを上書きする")
    parser.add_argument(
        "--preview",
        metavar="PATH",
        help="検出したノートを単純な音で鳴らした確認用WAV（モノラル）を書き出す。元の曲と聴き比べて、音の誤りに気づくために使う",
    )
    parser.add_argument(
        "--debug-dir",
        help="途中経過（bass.wav・ノートCSV・MIDI・summary.txt）を保存するディレクトリ。省略時は何も保存しない",
    )
    parser.add_argument(
        "--bpm",
        type=_bpm_float,
        help=f"BPMを手動で指定（{MIN_BPM:g}〜{MAX_BPM:g}）。省略時は自動検出。倍・半分に検出されたときはこれで直す",
    )
    parser.add_argument(
        "--first-beat",
        type=_first_beat_float,
        metavar="SEC",
        help="1小節目の1拍目の時刻（秒）。小節線がずれるときに指定する。--start を指定したときは"
        "その位置を 0 とした時刻。BPM自動検出のときは、指定値に最も近い検出拍を1小節目の頭にする",
    )
    parser.add_argument(
        "--max-size-mb",
        type=_max_size_mb,
        default=DEFAULT_MAX_SIZE_BYTES / (1024 * 1024),
        help="入力ファイルのサイズ上限（MB、既定: %(default)s）",
    )
    parser.add_argument(
        "--max-duration-min",
        type=_positive_finite_float,
        default=DEFAULT_MAX_DURATION_SEC / 60,
        metavar="MIN",
        help="音源の再生時間の上限（分、既定: %(default)g）。--start / --end を指定したときは切り出し後の長さで判定する",
    )
    parser.add_argument(
        "--engine",
        choices=ENGINES,
        default=DEFAULT_ENGINE,
        help="音程検出の方式（既定: %(default)s。単音の基音追跡。basic-pitch は従来の方式）",
    )
    parser.add_argument(
        "--min-confidence",
        type=_unit_interval_float,
        default=0.0,
        metavar="X",
        help="音の確からしさ（0〜1）がこれ未満のノートを除く（既定: %(default)s = 除かない。"
        "確からしさは pYIN 方式のときだけ付く）",
    )
    parser.add_argument(
        "--min-velocity-ratio",
        type=_positive_finite_float,
        metavar="R",
        help="音量が曲全体の中央値の R 倍未満のノートを除く（0 より大きい数。例: 0.3）。"
        "省略時は除かない。音量の分からないノート（--from-notes で読んだもの）は残す",
    )
    parser.add_argument(
        "--min-note-ms",
        type=_min_note_ms,
        metavar="MS",
        help=f"これより短いノートを除く最小ノート長（ミリ秒、0 より大きく {MAX_MIN_NOTE_MS:g} 以下、"
        f"既定: {DEFAULT_MIN_DURATION * 1000:g}）。大きくするとすっきり、小さくすると細かい音が残る",
    )
    parser.add_argument(
        "--strings",
        type=int,
        help=f"弦数のプリセット（{', '.join(map(str, STRING_COUNT_PRESETS))}）。5弦は B0 E1 A1 D2 G2",
    )
    parser.add_argument(
        "--tuning",
        help="開放弦を低い弦から音名のカンマ区切りで指定（例: B0,E1,A1,D2,G2）。"
        f"プリセット名（{', '.join(TUNING_PRESETS)}）も可。省略時は標準4弦（E1,A1,D2,G2）",
    )
    parser.add_argument(
        "--max-fret",
        type=_max_fret_int,
        metavar="N",
        help=f"使う最大フレット（0〜{DEFAULT_MAX_FRET}、既定: {DEFAULT_MAX_FRET}）。"
        "これを超える音は --fold-octave で収めるか、弾けない音として警告する",
    )
    parser.add_argument(
        "--max-span",
        type=_max_span_int,
        metavar="N",
        help=f"同時発音のフレット幅の上限（1〜{DEFAULT_MAX_FRET}）。この幅に収まる運指があれば優先する。"
        "手が小さい人や初心者向け（例: 3）。省略時は制限なし",
    )
    parser.add_argument(
        "--transpose",
        type=_transpose_int,
        default=0,
        metavar="N",
        help=f"全ノートを半音単位で移調する（-{MAX_TRANSPOSE}〜{MAX_TRANSPOSE}、既定: %(default)s）。"
        "音域外になった音は、--fold-octave なら折り返し、なければ除く",
    )
    parser.add_argument(
        "--time-signature",
        help="拍子（例: 3/4, 6/8）。分母は 1,2,4,8,16（既定: 4/4。自動検出はしない）",
    )
    parser.add_argument(
        "--grid",
        type=int,
        metavar="N",
        help="量子化の細かさ（全音符の分割数: " + ", ".join(map(str, GRIDS)) + f"。12 は3連系。既定: {DEFAULT_GRID}）",
    )
    parser.add_argument(
        "--width",
        type=_width_int,
        default=DEFAULT_WIDTH,
        metavar="N",
        help=f"TABを折り返す桁数（{MIN_WIDTH} 以上の整数、既定: %(default)s）。"
        "1小節が収まらないときは、その小節を単独の行にする",
    )
    parser.add_argument(
        "--fold-octave",
        action="store_true",
        help="弾ける音域の外の音を1オクターブずつ動かして収める（低すぎる音は上げ、高すぎる音は下げる。既定: オフ）",
    )
    parser.add_argument(
        "--no-octave-fix",
        action="store_true",
        help="前後から1オクターブずれた孤立音を自動で直す補正を無効にする（--from-notes では常に補正しない）",
    )
    parser.add_argument(
        "--start",
        type=_non_negative_finite_float,
        metavar="SEC",
        help="処理を始める位置（秒、WAV / FLAC / OGG のみ）。省略時は曲の先頭。警告などの秒数は、この位置を 0 として数える"
        "（--timestamps の時刻は元の音源の時刻）",
    )
    parser.add_argument(
        "--end",
        type=_non_negative_finite_float,
        metavar="SEC",
        help="処理を終える位置（秒、WAV / FLAC / OGG のみ）。省略時は曲の末尾",
    )
    parser.add_argument(
        "--trim",
        action="store_true",
        help="最初のノートが入る小節の前にある空小節をTABから除き、先頭から詰める（テキストTABのみ。MIDIは変えない）。"
        "BPMは変わらず、小節番号は詰めた後の番号になる。除いた小節数は要約に出す",
    )
    parser.add_argument(
        "--no-collapse-rests",
        action="store_true",
        help="2小節以上続く空小節を「(N小節休み)」の1行にまとめず、全小節を表示する（テキストTABのみ）",
    )
    parser.add_argument(
        "--timestamps",
        action="store_true",
        help="テキストTABの各段の上に、その段の先頭小節の時刻（m:ss）を表示する。--start を指定したときは元の音源の時刻",
    )
    parser.add_argument(
        "--show-duration",
        action="store_true",
        help="テキストTABで、2列以上の長さの音の後ろに「=」を付ける（同じ弦の次の音の手前まで）。"
        "長さは検出結果によるため、減衰の大きい音は実際の演奏より短くなることがある",
    )
    parser.add_argument(
        "--mono",
        action="store_true",
        help="時間が重なるノートを、後から始まるノートの開始で前のノートを切って整理する"
        "（同時に始まるノート＝和音は切らない）。省略時は整理しない。切り詰めた件数は要約に出す",
    )
    parser.add_argument(
        "--no-separate",
        action="store_true",
        help="音源分離を行わず、入力WAVをベース単体のものとして扱う（ベース単体のWAV用。"
        "--debug-dir の bass.wav の再利用など。全曲ミックスを渡すと精度が落ちる）",
    )
    parser.add_argument(
        "--reuse-stem",
        action="store_true",
        help="--debug-dir に保存済みの分離ベース音源（bass.wav）を使い、分離を飛ばす。"
        "入力ファイルのサイズ・更新時刻（と --start/--end）が保存時と同じときだけ有効で、違えば通常どおり分離する。"
        "--debug-dir が必須。--no-separate とは併用できない。本ツールが書いた stem_meta.json がある debug-dir 内のファイルは "
        "--force なしでも上書きする（それ以外で上書きするには --force が必要）",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        help="設定ファイル（TOML）のパス。tuning・strings・max_fret・grid・time_signature の既定値を書ける。"
        "省略時はカレントディレクトリ、次にホーム直下の bass-tab.toml を使う。CLI引数が優先",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="入力・出力先・設定を検証し、長さと処理時間の目安を表示して終了する。分離・音程検出は行わず、ファイルも作らない",
    )
    parser.add_argument("--quiet", "-q", action="store_true", help="進捗表示を出さない")
    parser.add_argument("--version", action="version", version=__version__)
    return parser


def _check_reuse_stem_conflicts(args) -> None:
    if not args.reuse_stem:
        return
    if args.from_notes:
        raise _fail("--reuse-stem と --from-notes は同時に指定できません")
    if not args.debug_dir:
        raise _fail("--reuse-stem には --debug-dir が必要です")
    if args.no_separate:
        raise _fail("--reuse-stem と --no-separate は同時に指定できません（--no-separate は分離を行わないため）")


def _check_from_notes_conflicts(args) -> None:
    if not args.from_notes:
        return
    conflict = None
    if args.input:
        conflict = "input と --from-notes は同時に指定できません"
    elif args.bpm is None and not _is_notes_json(args.from_notes):
        conflict = "--from-notes のときは --bpm が必須です（JSON形式なら、ファイル内のBPMを使うので省略できます）"
    elif args.debug_dir:
        conflict = "--from-notes と --debug-dir は同時に指定できません"
    elif args.start is not None or args.end is not None:
        conflict = "--from-notes と --start / --end は同時に指定できません"
    elif args.no_separate:
        conflict = "--from-notes と --no-separate は同時に指定できません"
    if conflict:
        raise _fail(conflict)


def _is_notes_json(path) -> bool:
    return Path(str(path)).suffix.lower() == ".json"


def _load_notes_doc(args):
    """--from-notes がJSONなら読み込んで返す（BPM・拍子・調弦の既定値に使う）。CSVなら None。"""
    if not args.from_notes or not _is_notes_json(args.from_notes):
        return None
    try:
        path = validate_notes_path(args.from_notes, max_size_bytes=int(args.max_size_mb * 1024 * 1024))
        return read_notes_json(path)
    except InputValidationError as e:
        raise _fail(str(e), EXIT_INPUT_FILE) from None


def _warn_notes_mismatch(label: str, cli_value, json_value) -> None:
    print(
        f"警告: {label} が、ノートJSONの値（{json_value}）と異なります。指定した値（{cli_value}）を使います",
        file=sys.stderr,
    )


def _notes_timing(doc, bpm: float) -> tuple[float, tuple[float, ...]]:
    """ノートJSONの (offset, beats)。BPMがJSONと異なる場合は beats を使わない（TAB生成と verify で共通）。"""
    if doc.beats and bpm != doc.bpm:
        print("警告: BPMが異なるため、ノートJSONの beats は使わず、offset だけを使います", file=sys.stderr)
        return doc.offset, ()
    return doc.offset, doc.beats


def _resolve_tuning(args) -> tuple | None:
    """--strings / --tuning から開放弦の並びを決める。None は標準4弦。"""
    if args.strings is not None and args.tuning is not None:
        raise _fail("--strings と --tuning は同時に指定できません")
    if args.strings is not None:
        if args.strings not in STRING_COUNT_PRESETS:
            choices = ", ".join(map(str, STRING_COUNT_PRESETS))
            raise _fail(f"--strings は {choices} のどれかで指定してください")
        return STRING_COUNT_PRESETS[args.strings]
    if args.tuning is not None:
        try:
            return parse_tuning(args.tuning)
        except ValueError as e:
            raise _fail(f"--tuning が不正です: {e}") from None
    return None


def _apply_config_file(args, doc=None) -> None:
    """設定ファイルの値を、CLIで指定されなかった項目の既定値として args に入れる。不正なら _Exit。"""
    try:
        values, _path = load_settings(args.config)
    except ConfigError as e:
        raise _fail(str(e)) from None
    if args.strings is None and args.tuning is None:  # 弦の指定がCLIにあれば、設定ファイルのものは使わない
        args.strings = values.get("strings")
        args.tuning = values.get("tuning")
    if args.max_fret is None:
        args.max_fret = values.get("max_fret")
    if args.max_span is None:
        args.max_span = values.get("max_span")
    if args.grid is None:
        args.grid = values.get("grid", DEFAULT_GRID)
    if args.time_signature is None:
        default_ts = f"{doc.beats_per_bar}/{doc.beat_unit}" if doc is not None else "4/4"
        args.time_signature = values.get("time_signature", default_ts)
        if "time_signature" in values:
            try:
                parse_time_signature(args.time_signature)
            except ValueError as e:
                raise _fail(f"設定ファイルの time_signature が不正です: {e}") from None


def _build_config(args) -> PipelineConfig:
    """引数の組み合わせを検証し、パイプライン設定にまとめる。不正なら _Exit。"""
    _check_reuse_stem_conflicts(args)
    _check_from_notes_conflicts(args)
    doc = _load_notes_doc(args)
    args.notes_doc = doc  # _validate_inputs で読み直さないよう持ち回る
    _apply_config_file(args, doc)
    try:
        beats_per_bar, beat_unit = parse_time_signature(args.time_signature)
    except ValueError as e:
        raise _fail(f"--time-signature が不正です: {e}") from None
    tuning = _resolve_tuning(args)
    offset = 0.0
    beat_times: tuple[float, ...] = ()
    if doc is not None:
        # CLI・設定ファイルで明示された値を優先し、省略された項目だけJSONの値を使う
        if args.bpm is None:
            args.bpm = doc.bpm
        elif args.bpm != doc.bpm:
            _warn_notes_mismatch("--bpm", f"{args.bpm:g}", f"{doc.bpm:g}")
        offset, beat_times = _notes_timing(doc, args.bpm)
        if (beats_per_bar, beat_unit) != (doc.beats_per_bar, doc.beat_unit):
            _warn_notes_mismatch(
                "拍子", f"{beats_per_bar}/{beat_unit}", f"{doc.beats_per_bar}/{doc.beat_unit}"
            )
        if tuning is None:
            tuning = doc.tuning
        elif tuning != doc.tuning:
            _warn_notes_mismatch("調弦", list(tuning), list(doc.tuning))
    if args.grid not in GRIDS:
        raise _fail(f"--grid は {', '.join(map(str, GRIDS))} のどれかで指定してください")
    try:
        check_time_signature_grid(beats_per_bar, beat_unit, args.grid)
    except ValueError as e:
        raise _fail(str(e)) from None
    return PipelineConfig(
        beats_per_bar=beats_per_bar,
        beat_unit=beat_unit,
        grid=args.grid,
        width=args.width,
        bpm=args.bpm,
        first_beat=args.first_beat,
        offset=offset,
        beat_times=beat_times,
        engine=args.engine,
        min_confidence=args.min_confidence,
        min_velocity_ratio=args.min_velocity_ratio,
        min_note_ms=args.min_note_ms,
        tuning=tuning,
        max_fret=args.max_fret,
        max_span=args.max_span,
        transpose=args.transpose,
        fold_octave=args.fold_octave,
        octave_fix=not args.no_octave_fix,
        no_separate=args.no_separate,
        trim=args.trim,
        collapse_rests=not args.no_collapse_rests,
        mono=args.mono,
        reuse_stem=args.reuse_stem,
        max_size=int(args.max_size_mb * 1024 * 1024),
        max_duration=args.max_duration_min * 60,
        midi_output=bool(args.output) and Path(args.output).suffix.lower() in (".mid", ".midi"),
        quiet=args.quiet,
        timestamps=args.timestamps,
        start_sec=args.start or 0.0,
        show_duration=args.show_duration,
    )


@dataclass
class _Inputs:
    input_path: Path
    output_path: Path | None
    debug_dir: Path | None
    notes_from_csv: list | None
    work_input: str
    preview_path: Path | None = None
    stem_meta: dict | None = None


def _validate_inputs(args, config: PipelineConfig, stack: contextlib.ExitStack) -> _Inputs:
    """入力・出力・デバッグ先・BPM・区間指定を検証する。不正なら _Exit。"""
    output_path = None
    preview_path = None
    debug_dir = None
    try:
        if args.from_notes:
            input_path = validate_notes_path(args.from_notes, max_size_bytes=config.max_size)
        else:
            input_path = validate_audio_path(args.input, max_size_bytes=config.max_size)
    except InputValidationError as e:
        raise _fail(str(e), EXIT_INPUT_FILE) from None
    try:
        if args.output:
            output_path = validate_output_path(args.output, input_path=input_path, force=args.force)
        if args.preview:
            preview_path = validate_output_path(args.preview, input_path=input_path, force=args.force)
            if output_path is not None and preview_path == output_path:
                raise InputValidationError(f"--preview が --output と同じパスです: {preview_path}")
        if args.debug_dir:
            # --reuse-stem は同じ debug-dir を使い回す前提なので、上書きを許す。
            # ただし利用者のファイルを消さないよう、本ツールが作った debug-dir に限る
            reusing_own_dir = args.reuse_stem and has_tool_stem_meta(Path(args.debug_dir))
            debug_dir = validate_debug_dir(args.debug_dir, input_path=input_path, force=args.force or reusing_own_dir)
        if debug_dir is not None:
            for label, path in (("出力先", output_path), ("--preview の出力先", preview_path)):
                if path is not None and path.parent == debug_dir and path.name in DEBUG_FILE_NAMES:
                    raise InputValidationError(
                        f"{label}がデバッグ用ファイルと同じパスです: {path}（別のファイル名にしてください）"
                    )
    except InputValidationError as e:
        raise _fail(str(e), EXIT_OUTPUT_DEST) from None
    if args.bpm is not None and not is_valid_bpm(args.bpm):
        raise _fail(f"--bpm は {MIN_BPM:g}〜{MAX_BPM:g} の範囲で指定してください")
    notes_from_csv = None
    if args.from_notes:
        try:
            if input_path.suffix.lower() == ".json":
                doc = getattr(args, "notes_doc", None)
                notes_from_csv = (doc if doc is not None else read_notes_json(input_path)).notes
            else:
                notes_from_csv = read_notes_csv(input_path)
        except InputValidationError as e:
            raise _fail(str(e), EXIT_INPUT_FILE) from None
    work_input = str(input_path)  # 検証済みの解決パス。区間指定があるときは、切り出した一時WAVに差し替える
    if notes_from_csv is None and (args.start is not None or args.end is not None):
        try:
            segment = trimmed_wav(input_path, args.start, args.end, max_seconds=config.max_duration)
            work_input = str(stack.enter_context(segment))
        except MissingSoundFileError as e:
            raise _fail(str(e), EXIT_PROCESSING_FAILED) from None
        except TooLongError as e:
            raise _fail(str(e), EXIT_INPUT_FILE) from None
        except InputValidationError as e:
            raise _fail(f"--start / --end が不正です: {e}") from None
    if notes_from_csv is None:  # 分離などの重い処理の前に、再生時間を検査する
        try:
            duration = audio_duration_seconds(work_input, config.max_duration)
            if duration is None:
                print(WARNING_UNKNOWN_DURATION, file=sys.stderr)
            else:
                check_duration(duration, config.max_duration)
        except InputValidationError as e:
            raise _fail(str(e), EXIT_INPUT_FILE) from None
    stem_meta = None
    if debug_dir is not None and notes_from_csv is None:
        try:
            stem_meta = make_stem_meta(input_path, args.start, args.end)
        except OSError:
            stem_meta = None  # 照合できなければ、再利用せず通常どおり分離する
    return _Inputs(input_path, output_path, debug_dir, notes_from_csv, work_input, preview_path, stem_meta)


def run_pipeline(
    work_input: str,
    notes_from_csv: list | None,
    config: PipelineConfig,
    debug_dir: Path | None = None,
    stem_meta: dict | None = None,
) -> PipelineResult:
    """分離 → 音程検出 → 補正 → BPM検出 → 運指 → TAB（またはMIDI）生成。argparse に依存しない。

    失敗時は、メッセージを標準エラー出力に出したうえで _Exit（終了コード付き）を投げる。
    """
    tuning = config.tuning
    tuning_kwargs = {} if tuning is None else {"tuning": tuning}
    if config.max_fret is not None:
        tuning_kwargs["max_fret"] = config.max_fret  # transcribe と assign_fingering の両方に渡す
    # 音域フィルタで捨てられる前に補正する必要があるため、transcribe に渡す
    fold_kwargs = {"fold_octave": True} if config.fold_octave else {}
    if config.transpose:
        fold_kwargs["transpose"] = config.transpose  # 移調後に弾ける音を、検出側の音域フィルタで落とさない
    progress = _make_progress(config.quiet)
    fold_kwargs["notify"] = _make_notify(config.quiet)
    stats = TranscribeStats()
    fold_kwargs["stats"] = stats
    if config.min_note_ms is not None:
        fold_kwargs["min_duration"] = config.min_note_ms / 1000

    if notes_from_csv is None:
        volume_warning = low_volume_warning(work_input)
        if volume_warning:
            print(volume_warning, file=sys.stderr)  # 警告なので quiet でも出す

    raw_notes: list = []
    silent_regions: list = []
    timings: dict[str, float] = {}  # 実行した段階だけ入れる（省いた段階は載せない）
    reused: list = []
    if notes_from_csv is not None:
        notes = notes_from_csv  # 分離・音程検出は行わない
    else:
        notes, code = _separate_and_transcribe(
            work_input,
            config,
            tuning_kwargs,
            fold_kwargs,
            debug_dir,
            config.max_size,
            progress,
            raw_notes,
            silent_regions,
            timings,
            stem_meta,
            reused,
        )
        if notes is None:
            raise _Exit(code)

    notes, low_confidence_count = drop_low_confidence(notes, config.min_confidence)
    quiet_removed_count = 0
    if config.min_velocity_ratio is not None:
        notes, quiet_removed_count = drop_quiet_notes(notes, config.min_velocity_ratio)

    effective_tuning = tuning if tuning is not None else STANDARD_TUNING
    effective_max_fret = config.max_fret if config.max_fret is not None else DEFAULT_MAX_FRET
    # 移調前の音に対する音域判定は、移調後の音域に合うよう -transpose だけずらした調弦で行う
    # （transcribe と同じ方法）
    shifted_tuning = tuple(t - config.transpose for t in effective_tuning)
    octave_jump_fixed = 0
    # ノート入力は手直し済み（または補正済み）なので、書かれた音高をそのまま使う
    if config.octave_fix and notes_from_csv is None:
        notes, octave_jump_fixed = fix_isolated_octave_jumps(
            notes, tuning=shifted_tuning, max_fret=effective_max_fret
        )

    # ノート入力は transcribe を通らないので、ここでオクターブ補正する。移調後の音域で一度だけ
    # 補正されるようにする
    if notes_from_csv is not None:
        notes = _fold(notes, shifted_tuning, effective_max_fret, config.fold_octave, fold_kwargs["notify"], stats)

    if config.transpose:
        notes, transposed_out = transpose_notes(
            notes, config.transpose, effective_tuning, effective_max_fret, config.fold_octave
        )
        stats.out_of_range += transposed_out
        if transposed_out:
            print(f"移調: {transposed_out} 音が弾ける音域の外になったため除きました", file=sys.stderr)

    overlap_trimmed = 0
    if config.mono:
        notes, overlap_trimmed = trim_overlaps(notes)

    if not notes:
        # 終了コードは 0 のまま（TABは出力する）。気づけるように警告だけ出す
        print(WARNING_NO_NOTES, file=sys.stderr)

    try:
        bpm = config.bpm
        offset = config.offset
        beats: list[float] = list(config.beat_times)
        if bpm is None:
            progress(PROGRESS_TEMPO_START)
            tempo_started = _clock()
            tempo = detect_tempo(work_input, max_size_bytes=config.max_size)
            bpm, offset, beats = tempo.bpm, tempo.offset, list(tempo.beats)
            if tempo.warning:
                print(f"警告: {tempo.warning}", file=sys.stderr)
            if not config.quiet:
                tempo_message = format_tempo_warning(check_tempo(bpm, beats))
                if tempo_message:
                    print(tempo_message, file=sys.stderr)
            timings[STAGE_TEMPO] = _clock() - tempo_started
            progress(PROGRESS_TEMPO_DONE)
        beat_origin = 0
        if config.first_beat is not None:
            offset, beat_origin = apply_first_beat(config.first_beat, beats)
        elif config.bpm is None and config.beat_unit == 4 and beats:
            # BPM自動検出のときだけ、小節の頭にする拍をノート列から推定する
            beat_origin = estimate_downbeat(notes, beats, config.beats_per_bar)
            offset = beats[beat_origin]
            if beat_origin:
                # 小節線が変わるので、--quiet でも知らせる
                base = "（--start の位置を0秒とした時刻）" if config.start_sec else ""
                print(
                    f"お知らせ: ベース音から推定して、{offset:.2f}秒{base}の拍を小節の頭にしました。"
                    f"ずれる場合は --first-beat で指定してください（最初の拍にするなら --first-beat {beats[0]:.2f}）",
                    file=sys.stderr,
                )
        elif beats:
            # 保存値の offset が指すビートを小節頭にする（--first-beat で作った出力を再現する）
            offset, beat_origin = apply_first_beat(offset, beats)
        progress(PROGRESS_FINGERING_START)
        fingering_started = _clock()
        export_kwargs = {}
        if tuning is not None:
            export_kwargs["string_names"] = string_names_for(tuning)
            export_kwargs["tuning"] = tuning
        result = assign_fingering(notes, max_span=config.max_span, **tuning_kwargs)
        trimmed_bars = 0
        if config.trim and not config.midi_output:
            trimmed_bars = count_leading_empty_bars(
                [a.note.start for a in result.assignments],
                bpm,
                config.beats_per_bar,
                config.beat_unit,
                offset,
                beats,
                config.grid,
                beat_origin,
            )
        output = to_text_tab(
            result.assignments,
            result.unplayable,
            bpm=bpm,
            offset=offset,
            beat_times=beats,
            beat_origin=beat_origin,
            beats_per_bar=config.beats_per_bar,
            beat_unit=config.beat_unit,
            bpm_auto=config.bpm is None,
            bpm_manual=config.bpm is not None,
            grid=config.grid,
            transpose=config.transpose,
            max_width=config.width,
            trim_bars=trimmed_bars,
            collapse_rests=config.collapse_rests,
            timestamps=config.timestamps,
            time_origin=config.start_sec,
            show_duration=config.show_duration,
            **export_kwargs,
        )
        if config.midi_output:
            # ノート0件は ValueError → 下で作成失敗として扱う
            try:
                output = to_midi_bytes(notes, bpm, offset, config.beats_per_bar, config.beat_unit)
            except ValueError as e:
                raise _fail(f"TAB譜の作成に失敗しました: {e}", EXIT_PROCESSING_FAILED) from None
        timings[STAGE_FINGERING] = _clock() - fingering_started
        progress(PROGRESS_FINGERING_DONE)
    except _Exit:
        raise
    except Exception as e:
        raise _fail(f"TAB譜の作成に失敗しました: {e}", EXIT_UNEXPECTED) from None

    debug_error = None
    if debug_dir is not None:
        # デバッグ用ファイルは補助の出力なので、失敗しても TAB を失わないように結果へ記録して続ける
        try:
            write_debug_files(
                debug_dir,
                raw=raw_notes,
                notes=notes,
                bpm=bpm,
                offset=offset,
                unplayable_count=len(result.unplayable),
                silent_regions=silent_regions,
                timings=timings,
                beats_per_bar=config.beats_per_bar,
                beat_unit=config.beat_unit,
                tuning=effective_tuning,
                beats=beats,
                beat_origin=beat_origin,
                grid=config.grid,
                placed_starts=[a.note.start for a in result.assignments],
                trimmed_bars=trimmed_bars,
            )
        except OSError as e:
            debug_error = e

    return PipelineResult(
        output=output,
        notes=notes,
        fingering=result,
        bpm=bpm,
        offset=offset,
        beats=beats,
        stats=stats,
        low_confidence_count=low_confidence_count,
        octave_jump_fixed=octave_jump_fixed,
        raw_notes=raw_notes,
        silent_regions=silent_regions,
        timings=timings,
        stem_reused=bool(reused),
        trimmed_bars=trimmed_bars,
        overlap_trimmed=overlap_trimmed,
        quiet_removed_count=quiet_removed_count,
        beat_origin=beat_origin,
        debug_error=debug_error,
    )


def _write_output(output, inputs: _Inputs, args) -> None:
    """TAB（またはMIDI）をファイルか標準出力に書く。失敗時は _Exit。"""
    if inputs.output_path is not None:
        try:
            write_output_atomic(inputs.output_path, output, input_path=inputs.input_path, force=args.force)
        except InputValidationError as e:
            raise _fail(str(e), EXIT_OUTPUT_DEST) from None
        except OSError as e:
            raise _fail(f"出力ファイルを書き込めません: {e}", EXIT_OUTPUT_DEST) from None
        return
    try:
        print(output)
        sys.stdout.flush()
    except BrokenPipeError:
        # パイプが先に閉じられた（| head など）。終了時の再フラッシュで例外が出ないよう標準出力を捨て先に差し替える
        with contextlib.suppress(OSError, ValueError):
            sys.stdout = open(os.devnull, "w")
        raise _Exit(EXIT_OUTPUT_DEST) from None
    except UnicodeEncodeError as e:
        raise _fail(
            f"標準出力の文字コードでTABを出力できません: {e}（--output でファイルに保存してください）",
            EXIT_OUTPUT_DEST,
        ) from None
    except OSError as e:
        raise _fail(f"標準出力に書き込めません: {e}", EXIT_OUTPUT_DEST) from None


def _report(res: PipelineResult, config: PipelineConfig) -> None:
    """弾きにくい箇所の警告（quiet でも出す）と、処理の要約を標準エラー出力に出す。"""
    assignments = res.fingering.assignments
    hard_message = format_hard_passages(
        find_hard_passages(assignments),
        res.bpm,
        res.offset,
        config.beats_per_bar,
        config.beat_unit,
        res.beats,
        config.grid,
        [a.note.start for a in assignments],
        res.trimmed_bars,
        res.beat_origin,
    )
    if hard_message:
        print(hard_message, file=sys.stderr)  # 警告なので quiet でも出す
    quality_message = format_quality_warning(
        compute_quality(
            res.notes,
            out_of_range=res.stats.out_of_range,
            low_confidence=res.low_confidence_count,
            too_short=res.stats.too_short,
        )
    )
    if quality_message:
        print(quality_message, file=sys.stderr)  # 警告なので quiet でも出す
    # 拍の位置が分かるとき（検出ビートあり、または --first-beat 指定）だけ判定する。MIDI は --grid を使わない
    if not config.midi_output and (res.beats or config.first_beat is not None):
        suggested = suggest_grid(
            [n.start for n in res.notes],
            res.bpm,
            config.grid,
            res.offset,
            res.beats,
            config.beats_per_bar,
            config.beat_unit,
        )
        if suggested is not None:
            print(
                f"警告: 音の位置が grid {config.grid} の列に合っていません。--grid {suggested} を試してください",
                file=sys.stderr,
            )  # 警告なので quiet でも出す
    if config.quiet:
        return
    midis = [a.note.midi for a in assignments]
    strings = [a.string for a in assignments]
    print(
        format_summary(
            note_count=len(res.notes),
            unplayable_count=len(res.fingering.unplayable),
            bpm=res.bpm,
            bpm_auto=config.bpm is None,
            lowest_midi=min(midis, default=None),
            highest_midi=max(midis, default=None),
            string_range=(min(strings), max(strings)) if strings else None,
            out_of_range_count=res.stats.out_of_range,
            octave_folded_count=res.stats.octave_folded,
            low_confidence_count=res.low_confidence_count,
            octave_jump_fixed_count=res.octave_jump_fixed,
            too_short_count=res.stats.too_short,
            overlap_trimmed_count=res.overlap_trimmed,
            quiet_removed_count=res.quiet_removed_count,
            timings=res.timings,
            stem_reused=res.stem_reused,
        ),
        file=sys.stderr,
    )
    if config.trim and not config.midi_output:
        print(f"トリム: 先頭の空小節 {res.trimmed_bars} 小節を除きました", file=sys.stderr)


def _format_minutes(seconds: float) -> str:
    if seconds < 60:
        return f"{max(1, round(seconds))}秒"
    return f"{round(seconds / 60)}分"


def format_dry_run(inputs: _Inputs, args, config: PipelineConfig) -> str:
    """--dry-run の要約文を作る。重い処理は行わない（長さを調べるだけ。MP3 は順に読んで数える）。"""
    lines = ["[dry-run] 検証に成功しました。処理は実行しません"]
    lines.append(f"  入力: {inputs.input_path}")
    duration = None
    if inputs.notes_from_csv is None:
        duration = audio_duration_seconds(inputs.work_input, config.max_duration)  # 検証済みなので例外は出ない
        if duration is None:
            lines.append("  長さ: 不明（soundfile が無いため、調べられません）")
        else:
            lines.append(f"  長さ: {duration:.1f} 秒")
    else:
        lines.append(f"  ノート数: {len(inputs.notes_from_csv)}")
    if inputs.output_path is not None:
        lines.append(f"  出力先: {inputs.output_path}")
    else:
        lines.append("  出力先: 標準出力")
    if inputs.debug_dir is not None:
        lines.append(f"  デバッグ用ディレクトリ: {inputs.debug_dir}")
    if inputs.preview_path is not None:
        lines.append(f"  確認用WAV: {inputs.preview_path}")
    settings = [
        f"形式={'MIDI' if config.midi_output else 'TAB'}",
        f"拍子={config.beats_per_bar}/{config.beat_unit}",
        f"BPM={'自動検出' if config.bpm is None else f'{config.bpm:g}'}",
        f"検出方式={config.engine}",
        f"最大フレット={config.max_fret if config.max_fret is not None else DEFAULT_MAX_FRET}",
        f"弦数={len(config.tuning) if config.tuning is not None else len(STANDARD_TUNING)}",
    ]
    if config.max_span is not None:
        settings.append(f"最大幅={config.max_span}")
    if config.transpose:
        settings.append(f"移調={config.transpose:+d}")
    if config.no_separate:
        settings.append("分離なし")
    if args.start is not None or args.end is not None:
        settings.append(f"区間={args.start if args.start is not None else 0:g}〜{'末尾' if args.end is None else f'{args.end:g}'}秒")
    lines.append("  設定: " + ", ".join(settings))
    if duration is not None:
        # CPUのみの環境のおおまかな目安。分離は曲の長さの 0.5〜2 倍程度、他は短い
        low, high = duration * (0.1 if config.no_separate else 0.5), duration * 2
        lines.append(
            f"  処理時間の目安: {_format_minutes(low)}〜{_format_minutes(high)}"
            "（目安です。環境により大きく変わります）"
        )
    return "\n".join(lines)


def _process_one(args, config: PipelineConfig, stack: contextlib.ExitStack) -> None:
    """1曲分の処理（検証 → パイプライン → 出力 → 要約）。失敗時は _Exit。"""
    progress = _make_progress(config.quiet)
    progress(PROGRESS_VALIDATE_START)
    inputs = _validate_inputs(args, config, stack)
    progress(PROGRESS_VALIDATE_DONE)
    if args.dry_run:
        if not config.quiet:
            print(format_dry_run(inputs, args, config), file=sys.stderr)
        return
    to_wav_bytes = None
    if inputs.preview_path is not None:
        # numpy は ml extra のため、--preview を使うときだけ読み込む
        try:
            from .preview import to_wav_bytes
        except ImportError:
            raise _fail(
                "--preview には numpy が必要です。`pip install bass-tab[ml]` でインストールしてください",
                EXIT_PROCESSING_FAILED,
            ) from None
    res = run_pipeline(inputs.work_input, inputs.notes_from_csv, config, inputs.debug_dir, inputs.stem_meta)
    progress(PROGRESS_OUTPUT_START)
    _write_output(res.output, inputs, args)
    kind = "MIDI" if config.midi_output else "TAB譜"
    if res.debug_error is not None:
        # 後の確認用WAVで打ち切られても伝わるように、ここで表示する（終了コードは最後に返す）
        print(f"エラー: デバッグ用ファイルを書き込めません（{kind}は出力済みです）: {res.debug_error}", file=sys.stderr)
    # 確認用WAVは補助の出力なので、合成に失敗しても TAB が残るように TAB の後で作る
    preview_error = None
    if inputs.preview_path is not None:
        try:
            preview_wav = to_wav_bytes(res.notes)
        except ValueError as e:
            preview_error = e
        else:
            try:
                write_output_atomic(inputs.preview_path, preview_wav, input_path=inputs.input_path, force=args.force)
            except InputValidationError as e:
                raise _fail(str(e), EXIT_OUTPUT_DEST) from None
            except OSError as e:
                raise _fail(f"確認用WAVを書き込めません: {e}", EXIT_OUTPUT_DEST) from None
    progress(PROGRESS_OUTPUT_DONE)
    _report(res, config)
    if preview_error is not None:
        failure = _fail(f"確認用WAVの作成に失敗しました（{kind}は出力済みです）: {preview_error}", EXIT_PROCESSING_FAILED)
        if res.debug_error is None:
            raise failure
    if res.debug_error is not None:
        raise _Exit(EXIT_OUTPUT_DEST)


def _plan_batch(args, config: PipelineConfig | None = None) -> list[tuple[str, Path]]:
    """複数入力の (入力, 出力パス) を決める。処理前に検証し、不正なら _Exit。"""
    if args.debug_dir:
        raise _fail("入力を複数指定したときは --debug-dir は使えません（1曲ずつ指定してください）")
    if args.preview:
        raise _fail("入力を複数指定したときは --preview は使えません（1曲ずつ指定してください）")
    if not args.output:
        raise _fail("入力を複数指定したときは、-o に出力ディレクトリを指定してください")
    out_dir = Path(args.output)
    if not out_dir.is_dir():
        raise _fail(f"出力先がディレクトリではないか、存在しません: {out_dir}", EXIT_OUTPUT_DEST)
    suffix = ".mid" if args.format == "mid" else ".txt"
    plan: list[tuple[str, Path]] = []
    seen: dict[str, str] = {}
    for item in args.input:
        name = Path(item).stem + suffix
        if name in seen:
            raise _fail(f"出力ファイル名が衝突します: {name}（{seen[name]} と {item}）", EXIT_OUTPUT_DEST)
        seen[name] = item
        plan.append((item, out_dir / name))
    # 重い処理を始める前に、全曲の入力と出力先をまとめて検証する
    max_size = config.max_size if config is not None else DEFAULT_MAX_SIZE_BYTES
    max_duration = config.max_duration if config is not None else DEFAULT_MAX_DURATION_SEC
    problems: list[str] = []
    code = EXIT_OUTPUT_DEST
    for item, out_path in plan:
        try:
            input_path = validate_audio_path(item, max_size_bytes=max_size)
            # 区間を切り出せる形式で区間指定があれば、切り出し後の長さで判定する
            segmented = (args.start is not None or args.end is not None) and (
                input_path.suffix.lower() in SEGMENT_EXTENSIONS
            )
            duration = audio_duration_seconds(input_path, None if segmented else max_duration)
            if duration is not None:
                if segmented:
                    end = duration if args.end is None else min(args.end, duration)
                    duration = end - max(args.start or 0.0, 0.0)  # 負の開始位置は、1曲ごとの検証で弾く
                check_duration(duration, max_duration)
        except InputValidationError as e:
            problems.append(f"{item}: {e}")
            code = EXIT_INPUT_FILE
            continue
        try:
            validate_output_path(out_path, input_path=input_path, force=args.force)
        except InputValidationError as e:
            problems.append(f"{item}: {e}")
    if problems:
        raise _fail("処理を始める前に問題が見つかりました:\n  " + "\n  ".join(problems), code)
    return plan


def _run_batch(args, config: PipelineConfig) -> int:
    plan = _plan_batch(args, config)
    config = replace(config, midi_output=args.format == "mid")
    succeeded = 0
    failed: list[str] = []
    for item, out_path in plan:
        print(f"== {item} ==", file=sys.stderr)
        one = copy.copy(args)
        one.input = item
        one.output = str(out_path)
        try:
            # 区間切り出しの一時ファイルは、1曲ごとに削除する
            with contextlib.ExitStack() as stack:
                _process_one(one, config, stack)
            succeeded += 1
        except _Exit as e:
            failed.append(item)
            print(f"失敗: {item}（終了コード {e.code}）。残りの曲を続けます", file=sys.stderr)
        except Exception as e:
            failed.append(item)
            print(f"失敗: {item}（予期しない問題: {e}）。残りの曲を続けます", file=sys.stderr)
    print(f"まとめ: 成功 {succeeded} 件、失敗 {len(failed)} 件", file=sys.stderr)
    for item in failed:
        print(f"  失敗: {item}", file=sys.stderr)
    return EXIT_PROCESSING_FAILED if failed else 0


def _run_doctor() -> int:
    """環境チェック。必須の依存が欠けていれば 0 以外を返す。"""
    from .doctor import format_report, has_missing_required, run_checks

    results = run_checks()
    print(format_report(results))
    return EXIT_DOCTOR_MISSING if has_missing_required(results) else 0


def build_verify_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bass-tab verify",
        description="ノートCSV/JSONが弾けるかを検証する（フレット範囲外・同時に押さえられない音・大きな移動）",
    )
    parser.add_argument("notes", help="ノートCSV/JSON（notes_clean.csv / notes_clean.json 等）")
    parser.add_argument(
        "--bpm",
        type=_bpm_float,
        help=f"小節番号の計算に使うBPM（{MIN_BPM:g}〜{MAX_BPM:g}）。CSVでは必須。JSONではファイル内の値より優先",
    )
    parser.add_argument("--time-signature", help="拍子（例: 3/4）。省略時はJSON内の値、CSVは 4/4")
    parser.add_argument("--grid", type=int, metavar="N", help=f"量子化の細かさ（既定: {DEFAULT_GRID}）")
    parser.add_argument("--strings", type=int, help="弦数のプリセット")
    parser.add_argument("--tuning", help="開放弦を低い弦から音名のカンマ区切りで指定")
    parser.add_argument("--max-fret", type=_max_fret_int, metavar="N", help=f"最大フレット（既定: {DEFAULT_MAX_FRET}）")
    parser.add_argument("--max-span", type=_max_span_int, metavar="N", help="同時発音のフレット幅の上限")
    parser.add_argument("--config", metavar="PATH", help="設定ファイル（TOML）のパス")
    return parser


def _verify(args) -> int:
    """ノートファイルを読み、問題の一覧を標準出力に出す。失敗時は _Exit。"""
    try:
        path = validate_notes_path(args.notes)
        doc = read_notes_json(path) if _is_notes_json(path) else None
        notes = doc.notes if doc is not None else read_notes_csv(path)
    except InputValidationError as e:
        raise _fail(str(e), EXIT_INPUT_FILE) from None
    bpm = args.bpm
    if bpm is None:
        if doc is None:
            raise _fail("CSVの検証には --bpm が必須です（小節番号の計算に使います）")
        bpm = doc.bpm
        if not is_valid_bpm(bpm):
            raise _fail(f"ノートJSONの bpm は {MIN_BPM:g}〜{MAX_BPM:g} の範囲にしてください", EXIT_INPUT_FILE)
    _apply_config_file(args, doc)
    try:
        beats_per_bar, beat_unit = parse_time_signature(args.time_signature)
    except ValueError as e:
        raise _fail(f"--time-signature が不正です: {e}") from None
    if args.grid not in GRIDS:
        raise _fail(f"--grid は {', '.join(map(str, GRIDS))} のどれかで指定してください")
    try:
        check_time_signature_grid(beats_per_bar, beat_unit, args.grid)
    except ValueError as e:
        raise _fail(str(e)) from None
    tuning = _resolve_tuning(args)
    if tuning is None:
        tuning = doc.tuning if doc is not None else STANDARD_TUNING
    max_fret = args.max_fret if args.max_fret is not None else DEFAULT_MAX_FRET

    problems = find_playability_problems(notes, tuning=tuning, max_fret=max_fret, max_span=args.max_span)
    if problems:
        offset, beats = (0.0, ()) if doc is None else _notes_timing(doc, bpm)
        # TAB生成と同じく、beats があれば offset が指す拍を小節の頭にする
        offset, beat_origin = apply_first_beat(offset, beats)
        bars = note_bar_numbers(
            [p.start for p in problems],
            bpm,
            beats_per_bar,
            beat_unit,
            offset,
            list(beats),
            grid=args.grid,
            beat_origin=beat_origin,
            # TAB に置かれる音だけを渡す（弾けない音は列を使わないので、小節番号がずれないようにする）
            all_starts=[
                a.note.start
                for a in assign_fingering(notes, tuning=tuning, max_fret=max_fret, max_span=args.max_span).assignments
            ],
        )
        lines = [VERIFY_FOUND.format(count=len(problems))]
        for bar, p in zip(bars, problems):
            name = "" if p.midi is None else midi_to_note_name(p.midi)
            detail = VERIFY_DETAILS[p.kind].format(name=name, midi=p.midi, amount=p.amount)
            lines.append(VERIFY_LINE.format(bar=bar, start=p.start, detail=detail))
        report = "\n".join(lines)
    else:
        report = VERIFY_OK.format(count=len(notes))
    _write_output(report, _Inputs(path, None, None, None, ""), args)
    return EXIT_VERIFY_PROBLEMS if problems else 0


def _run_verify(argv: list[str]) -> int:
    args = build_verify_parser().parse_args(argv)
    try:
        return _verify(args)
    except _Exit as e:
        return e.code


def build_compare_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bass-tab compare",
        description="正解のノートCSV/JSONと検出結果を比べて、精度（適合率・再現率）を表示する",
    )
    parser.add_argument("reference", help="正解のノートCSV/JSON（手直ししたもの）")
    parser.add_argument("detected", help="検出結果のノートCSV/JSON（notes_clean.csv 等）")
    parser.add_argument(
        "--tolerance",
        type=_non_negative_finite_float,
        default=DEFAULT_TOLERANCE_SEC * 1000,
        metavar="MS",
        help="同じ音とみなす開始時刻の差の上限（ミリ秒、0 以上。既定: %(default)g）",
    )
    parser.add_argument(
        "--details", action="store_true", help="違う音を開始時刻順に一覧表示する（秒数・種類・音名）"
    )
    return parser


def _read_compare_notes(label: str, name: str) -> tuple[Path, list]:
    """比較するノートファイルを読み、(解決済みパス, ノート列) を返す。不正なら _Exit。"""
    try:
        path = validate_notes_path(name)
        notes = read_notes_json(path).notes if _is_notes_json(path) else read_notes_csv(path)
    except InputValidationError as e:
        raise _fail(f"{label}ファイル: {e}", EXIT_INPUT_FILE) from None
    return path, notes


def _format_compare_details(result: Comparison) -> str:
    """違う音を開始時刻順の一覧にする。組の時刻は正解側の開始時刻を使う。"""
    lines: list[tuple[float, str]] = []
    for template, pairs in (
        (COMPARE_LINE_OCTAVE, result.octave_pairs),
        (COMPARE_LINE_PITCH, result.pitch_pairs),
    ):
        for ref, det in pairs:
            names = {"reference": midi_to_note_name(ref.midi), "detected": midi_to_note_name(det.midi)}
            lines.append((ref.start, template.format(start=ref.start, **names)))
    for note in result.missed_notes:
        name = midi_to_note_name(note.midi)
        lines.append((note.start, COMPARE_LINE_MISSED.format(start=note.start, reference=name)))
    for note in result.extra_notes:
        name = midi_to_note_name(note.midi)
        lines.append((note.start, COMPARE_LINE_EXTRA.format(start=note.start, detected=name)))
    if not lines:
        return COMPARE_DETAILS_NONE
    lines.sort(key=lambda item: item[0])
    return "\n".join([COMPARE_DETAILS_HEADER, *(line for _, line in lines)])


def _compare(args) -> None:
    """2つのノートファイルを比べて、結果を標準出力に出す。失敗時は _Exit。"""
    path, reference = _read_compare_notes("正解", args.reference)
    _, detected = _read_compare_notes("検出", args.detected)
    result = compare_notes(reference, detected, args.tolerance / 1000)
    report = COMPARE_REPORT.format(
        reference=result.reference_count,
        detected=result.detected_count,
        tolerance_ms=args.tolerance,
        matched=result.matched,
        octave=result.octave_errors,
        pitch=result.pitch_errors,
        missed=result.missed,
        extra=result.extra,
        precision=result.precision,
        recall=result.recall,
    )
    if args.details:
        report = f"{report}\n{_format_compare_details(result)}"
    _write_output(report, _Inputs(path, None, None, None, ""), args)


def _run_compare(argv: list[str]) -> int:
    args = build_compare_parser().parse_args(argv)
    try:
        _compare(args)
    except _Exit as e:
        return e.code
    return 0


def _run(argv: list[str] | None, stack: contextlib.ExitStack) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv == ["doctor"]:  # サブコマンド。通常のTAB生成の引数解析には触れない
        return _run_doctor()
    if argv[:1] == ["verify"]:  # サブコマンド。モデルは読み込まない
        return _run_verify(argv[1:])
    if argv[:1] == ["compare"]:  # サブコマンド。モデルは読み込まない
        return _run_compare(argv[1:])
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.input and not args.from_notes:
        parser.print_help()
        return 0
    try:
        if len(args.input) > 1:
            if args.from_notes:
                raise _fail("input と --from-notes は同時に指定できません")
            config = _build_config(args)
            return _run_batch(args, config)
        args.input = args.input[0] if args.input else None
        config = _build_config(args)
        _process_one(args, config, stack)
    except _Exit as e:
        return e.code
    return 0


if __name__ == "__main__":
    sys.exit(main())
