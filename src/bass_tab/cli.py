"""コマンドラインの入口（フェーズ1で実装していく）。"""
import argparse
import sys

from . import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bass-tab", description="WAV からベースのTAB譜を作る")
    parser.add_argument("input", nargs="?", help="入力のWAVファイル")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    if not args.input:
        parser.print_help()
        return 0
    print("未実装：パイプラインはこれから作ります", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
