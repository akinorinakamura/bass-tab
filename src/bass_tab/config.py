"""設定ファイル（bass-tab.toml）の読み込みと検証。優先順位は CLI引数 > 設定ファイル > 組み込み既定値。

探索するのは、カレントディレクトリとホームディレクトリ直下の固定名 bass-tab.toml だけ。
それ以外の場所は --config で明示的に指定したときだけ読む。
"""
from pathlib import Path
import tomllib

from .export import GRIDS
from .models import DEFAULT_MAX_FRET, STRING_COUNT_PRESETS, parse_tuning

CONFIG_FILE_NAME = "bass-tab.toml"
MAX_CONFIG_BYTES = 64 * 1024  # 設定ファイルとしては十分に大きい上限
KNOWN_KEYS = ("tuning", "strings", "max_fret", "max_span", "grid", "time_signature")


class ConfigError(Exception):
    """設定ファイルの問題。メッセージは日本語で、該当のキー名を含める。"""


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)  # bool は int の一種なので除く


def _validate(values: dict, source: Path) -> dict:
    for key in values:
        if key not in KNOWN_KEYS:
            raise ConfigError(f"設定ファイル {source} に未知のキーがあります: {key}（使えるキー: {', '.join(KNOWN_KEYS)}）")
    if "tuning" in values and "strings" in values:
        raise ConfigError(f"設定ファイル {source}: tuning と strings は同時に指定できません")
    if "tuning" in values:
        value = values["tuning"]
        if not isinstance(value, str):
            raise ConfigError(f"設定ファイル {source}: tuning は文字列で指定してください（例: \"B0,E1,A1,D2,G2\"）")
        try:
            parse_tuning(value)
        except ValueError as e:
            raise ConfigError(f"設定ファイル {source}: tuning が不正です: {e}") from None
    if "strings" in values:
        value = values["strings"]
        if not _is_int(value) or value not in STRING_COUNT_PRESETS:
            choices = ", ".join(map(str, STRING_COUNT_PRESETS))
            raise ConfigError(f"設定ファイル {source}: strings は {choices} のどれかの整数で指定してください")
    if "max_fret" in values:
        value = values["max_fret"]
        if not _is_int(value) or not 0 <= value <= DEFAULT_MAX_FRET:
            raise ConfigError(f"設定ファイル {source}: max_fret は 0〜{DEFAULT_MAX_FRET} の整数で指定してください")
    if "max_span" in values:
        value = values["max_span"]
        if not _is_int(value) or not 1 <= value <= DEFAULT_MAX_FRET:
            raise ConfigError(f"設定ファイル {source}: max_span は 1〜{DEFAULT_MAX_FRET} の整数で指定してください")
    if "grid" in values:
        value = values["grid"]
        if not _is_int(value) or value not in GRIDS:
            raise ConfigError(f"設定ファイル {source}: grid は {', '.join(map(str, GRIDS))} のどれかの整数で指定してください")
    if "time_signature" in values and not isinstance(values["time_signature"], str):
        raise ConfigError(f"設定ファイル {source}: time_signature は文字列で指定してください（例: \"3/4\"）")
    return values


def load_config(path: Path) -> dict:
    """設定ファイルを読んで検証し、キーと値の辞書を返す。問題があれば ConfigError。"""
    try:
        if not path.is_file():
            raise ConfigError(f"設定ファイルが見つかりません（通常のファイルではありません）: {path}")
        if path.stat().st_size > MAX_CONFIG_BYTES:
            raise ConfigError(f"設定ファイルが大きすぎます（{MAX_CONFIG_BYTES // 1024} KB 以下にしてください）: {path}")
        values = tomllib.loads(path.read_bytes().decode("utf-8-sig"))  # BOM付きも読む
    except UnicodeDecodeError as e:
        raise ConfigError(f"設定ファイル {path} を UTF-8 として読めません: {e}") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"設定ファイル {path} の書き方が不正です: {e}") from None
    except OSError as e:
        raise ConfigError(f"設定ファイルを読めません: {path}: {e}") from None
    return _validate(values, path)


def find_default_config(cwd: Path | None = None, home: Path | None = None) -> Path | None:
    """カレントディレクトリ → ホーム直下の順に、固定名の設定ファイルを探す。なければ None。"""
    for base in (cwd or Path.cwd(), home or Path.home()):
        candidate = base / CONFIG_FILE_NAME
        if candidate.is_file():
            return candidate
    return None


def load_settings(explicit: str | None, cwd: Path | None = None, home: Path | None = None) -> tuple[dict, Path | None]:
    """--config の指定があればそれを、なければ既定の場所を読む。(値の辞書, 読んだパス) を返す。"""
    try:
        path = Path(explicit) if explicit else find_default_config(cwd, home)
    except (OSError, RuntimeError):  # ホームを解決できない環境
        path = None
    if path is None:
        return {}, None
    return load_config(path), path
