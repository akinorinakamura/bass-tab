"""コマンドラインの入口。検証 → 分離 → 音程検出 → 割り当て → TAB出力 をつなぐ。"""
import argparse
import sys

from . import __version__
from .audio_input import (
    DEFAULT_MAX_SIZE_BYTES,
    InputValidationError,
    validate_audio_path,
    validate_output_path,
)
from .export import MissingDependencyError, to_gp, to_text_tab
from .fingering import assign_fingering
from .separate import SeparationError, separated_bass
from .tempo import DEFAULT_BPM, MAX_BPM, MIN_BPM, detect_bpm, is_valid_bpm
from .transcribe import TranscriptionError, transcribe

EXIT_UNEXPECTED = 1
EXIT_INVALID_INPUT = 2
EXIT_SEPARATION_FAILED = 3
EXIT_TRANSCRIPTION_FAILED = 4
EXIT_OUTPUT_FAILED = 5
EXIT_MISSING_DEPENDENCY = 6


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bass-tab", description="WAV からベースのTAB譜を作る")
    parser.add_argument("input", nargs="?", help="入力のWAVファイル")
    parser.add_argument("--output", "-o", help="出力ファイルのパス（省略時は標準出力）。拡張子が .gp なら Guitar Pro 形式")
    parser.add_argument("--force", action="store_true", help="既存の出力ファイルを上書きする")
    parser.add_argument(
        "--bpm",
        type=float,
        help=f"BPMを手動で指定（{MIN_BPM:g}〜{MAX_BPM:g}）。省略時は自動検出",
    )
    parser.add_argument(
        "--max-size-mb",
        type=float,
        default=DEFAULT_MAX_SIZE_BYTES / (1024 * 1024),
        help="入力ファイルのサイズ上限（MB、既定: %(default)s）",
    )
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    if not args.input:
        parser.print_help()
        return 0
    max_size = int(args.max_size_mb * 1024 * 1024)
    output_path = None
    try:
        input_path = validate_audio_path(args.input, max_size_bytes=max_size)
        if args.output:
            output_path = validate_output_path(args.output, input_path=input_path, force=args.force)
    except InputValidationError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    as_gp = output_path is not None and output_path.suffix.lower() == ".gp"
    if args.bpm is not None and not is_valid_bpm(args.bpm):
        print(f"エラー: --bpm は {MIN_BPM:g}〜{MAX_BPM:g} の範囲で指定してください", file=sys.stderr)
        return EXIT_INVALID_INPUT

    try:
        # 一時ファイルは with を抜ける時（成功・失敗とも）に削除される
        with separated_bass(args.input, max_size_bytes=max_size) as bass_wav:
            try:
                notes = transcribe(bass_wav)
            except TranscriptionError as e:
                print(f"エラー: 音程検出に失敗しました: {e}", file=sys.stderr)
                return EXIT_TRANSCRIPTION_FAILED
    except SeparationError as e:
        print(f"エラー: 音源分離に失敗しました: {e}", file=sys.stderr)
        return EXIT_SEPARATION_FAILED
    except InputValidationError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    except Exception as e:
        print(f"エラー: 音源の処理中に予期しない問題が起きました: {e}", file=sys.stderr)
        return EXIT_UNEXPECTED

    try:
        bpm = args.bpm
        if bpm is None:
            bpm = detect_bpm(args.input)
            if not is_valid_bpm(bpm):
                print(
                    f"警告: BPMを正しく検出できませんでした。{DEFAULT_BPM:g} で続行します",
                    file=sys.stderr,
                )
                bpm = DEFAULT_BPM
        result = assign_fingering(notes)
        if as_gp:
            if result.unplayable:
                print(
                    f"警告: 弾けない音が {len(result.unplayable)} 個あり、.gp には含めませんでした",
                    file=sys.stderr,
                )
            to_gp(result.assignments, bpm, output_path)
        else:
            tab = to_text_tab(result.assignments, result.unplayable, bpm=bpm)
    except MissingDependencyError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return EXIT_MISSING_DEPENDENCY
    except OSError as e:
        print(f"エラー: 出力ファイルを書き込めません: {e}", file=sys.stderr)
        return EXIT_OUTPUT_FAILED
    except Exception as e:
        print(f"エラー: TAB譜の作成に失敗しました: {e}", file=sys.stderr)
        return EXIT_UNEXPECTED

    if as_gp:
        return 0
    if output_path is not None:
        try:
            output_path.write_text(tab, encoding="utf-8")
        except OSError as e:
            print(f"エラー: 出力ファイルを書き込めません: {e}", file=sys.stderr)
            return EXIT_OUTPUT_FAILED
    else:
        print(tab)
    return 0


if __name__ == "__main__":
    sys.exit(main())
