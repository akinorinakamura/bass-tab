"""音源分離（Demucs のラッパー）。WAV からベースのステムだけを取り出す。"""
import contextlib
import importlib
import os
import shutil
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

from .audio_input import DEFAULT_MAX_SIZE_BYTES, validate_audio_path

MODEL_NAME = "htdemucs"


class SeparationError(Exception):
    """音源分離に失敗した。"""


class DemucsNotInstalledError(SeparationError):
    """Demucs が未導入。"""


def _mp3_hint(src: Path) -> str:
    """MP3 のデコードは環境（ffmpeg の有無など）に左右されるので、失敗時に添える対処法。"""
    if src.suffix.lower() != ".mp3":
        return ""
    return "。MP3を読めない可能性があります。ffmpeg をインストールするか、WAVに変換してから指定してください"


def separate_bass(
    wav_path: str | os.PathLike[str],
    work_dir: str | os.PathLike[str],
    max_size_bytes: int = DEFAULT_MAX_SIZE_BYTES,
) -> Path:
    """WAV からベースのステムを分離し、work_dir 内のWAVのパスを返す。

    入力は validate_audio_path で検証する。Demucs は呼び出し時に初めて import する。
    """
    src = validate_audio_path(wav_path, max_size_bytes=max_size_bytes)
    out_dir = Path(work_dir)
    if not out_dir.is_dir():
        raise SeparationError(f"作業ディレクトリが存在しません: {out_dir}")
    try:
        demucs_separate = importlib.import_module("demucs.separate")
    except ImportError:
        raise DemucsNotInstalledError(
            "Demucs が見つかりません。`pip install bass-tab[ml]` でインストールしてください。"
        ) from None

    try:
        # Demucs は進捗を print で標準出力に出す。TAB出力と混ざらないよう標準エラーへ回す
        with contextlib.redirect_stdout(sys.stderr):
            demucs_separate.main(["-n", MODEL_NAME, "--two-stems", "bass", "-o", str(out_dir), str(src)])
    except SystemExit as e:
        # demucs は失敗時に sys.exit することがある
        if e.code not in (0, None):
            raise SeparationError(f"Demucs が失敗しました（終了コード: {e.code}）{_mp3_hint(src)}") from None
    except Exception as e:
        raise SeparationError(f"Demucs が失敗しました: {e}{_mp3_hint(src)}") from e

    # 出力は <out>/<モデル名>/<入力のファイル名(拡張子なし)>/bass.wav。版差に備えて探索もする
    expected = out_dir / MODEL_NAME / src.stem / "bass.wav"
    if expected.is_file():
        return expected
    found = sorted(out_dir.rglob("bass.wav"))
    if found:
        return found[0]
    raise SeparationError("Demucs の出力に bass.wav が見つかりません")


@contextlib.contextmanager
def separated_bass(
    wav_path: str | os.PathLike[str],
    max_size_bytes: int = DEFAULT_MAX_SIZE_BYTES,
) -> Iterator[Path]:
    """一時ディレクトリでベースを分離し、ブロックを抜けたら一時ファイルを削除する。"""
    tmp = tempfile.mkdtemp(prefix="bass_tab_")
    try:
        yield separate_bass(wav_path, tmp, max_size_bytes=max_size_bytes)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
