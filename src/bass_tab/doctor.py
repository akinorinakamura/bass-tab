"""環境チェック（bass-tab doctor）。依存が見つかるかだけを調べる。

モデルのダウンロードや推論は行わない。importlib と shutil.which だけで判定する。
"""
import importlib.util
import shutil
import sys
from dataclasses import dataclass
from typing import Callable

MIN_PYTHON = (3, 11)  # pyproject.toml の requires-python と合わせる
INSTALL_HINT = 'pip install ".[ml]"'
BASIC_PITCH_HINT = 'pip install ".[basic-pitch]"（Python 3.11 を推奨）'


@dataclass(frozen=True)
class Dependency:
    name: str  # 表示名
    kind: str  # "module"（import できるか）か "command"（PATH にあるか）
    target: str  # import 名 または コマンド名
    required: bool
    purpose: str
    package: str | None = None  # pyproject の extra にある配布名（extra 外なら None）
    hint: str = INSTALL_HINT


# 依存の一覧はここだけに置く（pyproject.toml の ml・basic-pitch extra と一致することをテストで確認する）
DEPENDENCIES: tuple[Dependency, ...] = (
    Dependency("numpy", "module", "numpy", True, "数値計算", package="numpy"),
    Dependency("librosa", "module", "librosa", True, "BPM検出・音程検出（pYIN）", package="librosa"),
    Dependency("demucs","module", "demucs", False, "ベースの音源分離（--no-separate なら不要）", package="demucs"),
    Dependency(
        "basic-pitch",
        "module",
        "basic_pitch",
        False,
        "音程検出（--engine basic-pitch のとき）",
        package="basic-pitch",
        hint=BASIC_PITCH_HINT,
    ),
    Dependency("pretty_midi", "module", "pretty_midi", False, "MIDI出力", package="pretty_midi"),
    Dependency(
        "ffmpeg",
        "command",
        "ffmpeg",
        False,
        "MP3 入力の音源分離など、一部の音声形式の読み込み",
        hint="OS のパッケージマネージャーで ffmpeg をインストールしてください（例: sudo apt install ffmpeg）",
    ),
)


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    required: bool
    purpose: str
    hint: str


def check_python(version: tuple | None = None) -> CheckResult:
    version = tuple(sys.version_info[:3]) if version is None else tuple(version)
    return CheckResult(
        name=f"Python {'.'.join(map(str, version[:3]))}",
        ok=version[:2] >= MIN_PYTHON,
        required=True,
        purpose="実行環境",
        hint=f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} 以上をインストールしてください",
    )


def check_dependency(
    dep: Dependency,
    find_module: Callable = importlib.util.find_spec,
    which: Callable = shutil.which,
) -> CheckResult:
    """1つの依存を調べる。モジュールは読み込まず、見つかるかだけを見る。"""
    if dep.kind == "module":
        try:
            ok = find_module(dep.target) is not None
        except (ImportError, ValueError):
            ok = False
    else:
        ok = which(dep.target) is not None
    return CheckResult(dep.name, ok, dep.required, dep.purpose, dep.hint)


def run_checks(
    find_module: Callable = importlib.util.find_spec,
    which: Callable = shutil.which,
    python_version: tuple | None = None,
) -> list[CheckResult]:
    results = [check_python(python_version)]
    results.extend(check_dependency(d, find_module, which) for d in DEPENDENCIES)
    return results


def has_missing_required(results: list[CheckResult]) -> bool:
    return any(r.required and not r.ok for r in results)


def format_report(results: list[CheckResult]) -> str:
    lines = ["環境チェック（○: あり / ×: 見つからない）"]
    for r in results:
        mark = "○" if r.ok else "×"
        kind = "必須" if r.required else "任意"
        lines.append(f"  {mark} {r.name}（{kind}: {r.purpose}）")
        if not r.ok:
            lines.append(f"      対処: {r.hint}")
    missing_required = [r.name for r in results if r.required and not r.ok]
    missing_optional = [r.name for r in results if not r.required and not r.ok]
    if missing_required:
        lines.append(f"エラー: 必須の依存が足りません: {', '.join(missing_required)}")
    else:
        lines.append("必須の依存はすべて揃っています")
    if missing_optional:
        lines.append(f"警告: 任意の依存が見つかりません（一部の機能が使えません）: {', '.join(missing_optional)}")
    return "\n".join(lines)
