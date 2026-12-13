"""入力WAV・出力先パスの検証。"""
from __future__ import annotations

import os
import wave
from pathlib import Path

# サイズ上限の既定値（バイト）。200MB
DEFAULT_MAX_SIZE_BYTES = 200 * 1024 * 1024


class InputValidationError(ValueError):
    """入力の検証に失敗したときの例外。メッセージはユーザーに見せる日本語。"""


def _reject_parent_refs(path: Path, label: str) -> None:
    if ".." in path.parts:
        raise InputValidationError(f"{label}に '..' を含めることはできません: {path}")


def validate_audio_path(path: str | os.PathLike[str], max_size_bytes: int = DEFAULT_MAX_SIZE_BYTES) -> Path:
    """入力WAVを検証し、解決済み（シンボリックリンクを辿った後）のパスを返す。

    シンボリックリンクは解決後のパスに対して、拡張子・種類・サイズ・ヘッダーを検証する。
    """
    raw = Path(path)
    _reject_parent_refs(raw, "入力パス")
    if raw.suffix.lower() != ".wav":
        raise InputValidationError(f"入力ファイルの拡張子は .wav にしてください: {raw}")
    try:
        resolved = raw.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError):
        raise InputValidationError(f"入力ファイルが見つかりません: {raw}") from None
    except (OSError, RuntimeError) as e:
        raise InputValidationError(f"入力パスを解決できません: {raw} ({e})") from None
    if resolved.suffix.lower() != ".wav":
        raise InputValidationError(f"リンク先の拡張子が .wav ではありません: {resolved}")
    if not resolved.is_file():
        raise InputValidationError(f"通常のファイルではありません（ディレクトリ等）: {raw}")
    try:
        size = resolved.stat().st_size
    except OSError as e:
        raise InputValidationError(f"入力ファイルを読めません: {raw} ({e})") from None
    if size > max_size_bytes:
        raise InputValidationError(
            f"ファイルサイズが上限を超えています: {size} バイト（上限 {max_size_bytes} バイト）"
        )
    try:
        with wave.open(str(resolved), "rb") as w:
            w.getparams()
    except (wave.Error, EOFError):
        raise InputValidationError(f"WAVファイルとして読めません（中身がWAVではありません）: {raw}") from None
    except OSError as e:
        raise InputValidationError(f"入力ファイルを読めません: {raw} ({e})") from None
    return resolved


def validate_output_path(
    path: str | os.PathLike[str],
    input_path: str | os.PathLike[str] | None = None,
    force: bool = False,
) -> Path:
    """出力先を検証し、絶対パスを返す。

    親ディレクトリが存在し、出力先がディレクトリ・シンボリックリンク・入力ファイルでないこと。
    既存ファイルは force=True のときだけ上書きを許す。
    """
    raw = Path(path)
    _reject_parent_refs(raw, "出力パス")
    if not raw.name:
        raise InputValidationError("出力パスが空です")
    full = Path.cwd() / raw
    parent = full.parent.resolve()
    if not parent.is_dir():
        raise InputValidationError(f"出力先の親ディレクトリが存在しません: {parent}")
    target = parent / full.name
    if target.is_symlink():
        raise InputValidationError(f"出力先がシンボリックリンクです: {raw}")
    if target.is_dir():
        raise InputValidationError(f"出力先がディレクトリです: {raw}")
    if input_path is not None:
        try:
            same = target.resolve() == Path(input_path).resolve()
        except (OSError, RuntimeError):
            same = False
        if same:
            raise InputValidationError(f"出力先が入力ファイルと同じです: {raw}")
    if target.exists() and not force:
        raise InputValidationError(f"出力先に既にファイルがあります（上書きするには --force）: {raw}")
    return target
