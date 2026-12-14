"""入力WAV・出力先パスの検証。"""
from __future__ import annotations

import os
import struct
import tempfile
from pathlib import Path

# サイズ上限の既定値（バイト）。200MB
DEFAULT_MAX_SIZE_BYTES = 200 * 1024 * 1024


# 受け付ける fmt チャンクの形式コード: PCM / IEEE float / WAVE_FORMAT_EXTENSIBLE
_ACCEPTED_FORMAT_CODES = {1, 3, 0xFFFE}
# fmt チャンクを探すために先頭から読む最大バイト数
_HEADER_SCAN_BYTES = 64 * 1024


class InputValidationError(ValueError):
    """入力の検証に失敗したときの例外。メッセージはユーザーに見せる日本語。"""


def _has_valid_wav_header(f) -> bool:
    """RIFF/WAVE のマジックと、fmt チャンクの形式コードを確認する。"""
    head = f.read(12)
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        return False
    data = f.read(_HEADER_SCAN_BYTES)
    pos = 0
    while pos + 8 <= len(data):
        chunk_id = data[pos : pos + 4]
        (chunk_size,) = struct.unpack("<I", data[pos + 4 : pos + 8])
        if chunk_id == b"fmt ":
            if chunk_size < 16 or pos + 10 > len(data):
                return False
            (code,) = struct.unpack("<H", data[pos + 8 : pos + 10])
            return code in _ACCEPTED_FORMAT_CODES
        pos += 8 + chunk_size + (chunk_size & 1)
    return False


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
        with open(resolved, "rb") as f:
            ok = _has_valid_wav_header(f)
    except OSError as e:
        raise InputValidationError(f"入力ファイルを読めません: {raw} ({e})") from None
    if not ok:
        raise InputValidationError(f"WAVファイルとして読めません（中身がWAVではありません）: {raw}")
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


def write_output_atomic(
    path: str | os.PathLike[str],
    text: str,
    input_path: str | os.PathLike[str] | None = None,
    force: bool = False,
) -> None:
    """出力先を書き込み直前に再検証し、同じディレクトリの一時ファイル経由で置き換える。

    書き込みに失敗しても既存ファイルは壊れず、一時ファイルも残らない。
    """
    target = validate_output_path(path, input_path=input_path, force=force)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


DEBUG_FILE_NAMES = ("bass.wav", "notes_raw.csv", "notes_clean.csv", "notes.mid", "summary.txt")


def validate_debug_dir(
    path: str | os.PathLike[str],
    input_path: str | os.PathLike[str] | None = None,
    force: bool = False,
) -> Path:
    """--debug-dir を検証し、絶対パスを返す（ディレクトリは作らない）。

    親ディレクトリが存在し、指定先がファイル・シンボリックリンクでないこと。
    中の保存対象ファイルは、入力ファイルと同じ・既存（force なし）のものを許さない。
    """
    raw = Path(path)
    _reject_parent_refs(raw, "デバッグ出力先")
    if not raw.name:
        raise InputValidationError("デバッグ出力先が空です")
    full = Path.cwd() / raw
    parent = full.parent.resolve()
    if not parent.is_dir():
        raise InputValidationError(f"デバッグ出力先の親ディレクトリが存在しません: {parent}")
    target = parent / full.name
    if target.is_symlink():
        raise InputValidationError(f"デバッグ出力先がシンボリックリンクです: {raw}")
    if target.exists():
        if not target.is_dir():
            raise InputValidationError(f"デバッグ出力先がディレクトリではありません: {raw}")
        for name in DEBUG_FILE_NAMES:
            validate_output_path(target / name, input_path=input_path, force=force)
    return target
