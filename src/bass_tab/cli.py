"""コマンドラインの入口（フェーズ1で実装していく）。"""
import argparse
import sys

from . import __version__
from .audio_input import (
    DEFAULT_MAX_SIZE_BYTES,
    InputValidationError,
    validate_audio_path,
    validate_output_path,
)

EXIT_INVALID_INPUT = 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bass-tab", description="WAV からベースのTAB譜を作る")
    parser.add_argument("input", nargs="?", help="入力のWAVファイル")
    parser.add_argument("--output", "-o", help="出力ファイルのパス")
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
    try:
        validate_audio_path(args.input, max_size_bytes=int(args.max_size_mb * 1024 * 1024))
        if args.output:
            validate_output_path(args.output)
    except InputValidationError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    print("未実装：パイプラインはこれから作ります", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
