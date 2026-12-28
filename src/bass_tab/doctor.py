"""環境チェック（bass-tab doctor）。依存が見つかるか（一部は版も）を調べる。

モデルのダウンロードや推論は行わない。importlib（版はパッケージのメタデータ）と shutil.which だけで判定する。
"""
import importlib.metadata
import importlib.util
import re
import shutil
import sys
from dataclasses import dataclass
from typing import Callable

MIN_PYTHON = (3, 11)  # pyproject.toml の requires-python と合わせる
INSTALL_HINT = 'pip install ".[ml]"（Python 3.14 以降は導入できないので 3.12 を使う）'
TORCH_BELOW = (2, 9)  # この版以降は使えない（pyproject.toml の ml extra と合わせる）
TORCH_HINT = f"{INSTALL_HINT}。2.9 未満が必要（README を参照）"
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
    below: tuple[int, int] | None = None  # この版以降は NG（None なら版を見ない）


# 依存の一覧はここだけに置く（pyproject.toml の ml・basic-pitch extra と一致することをテストで確認する）
DEPENDENCIES: tuple[Dependency, ...] = (
    Dependency("numpy", "module", "numpy", True, "数値計算", package="numpy"),
    Dependency("librosa", "module", "librosa", True, "BPM検出・音程検出（pYIN）", package="librosa"),
    Dependency("demucs", "module", "demucs", False, "ベースの音源分離（--no-separate なら不要）", package="demucs"),
    Dependency(
        "torch",
        "module",
        "torch",
        False,
        "ベースの音源分離（2.9 未満。--no-separate なら不要）",
        package="torch",
        hint=TORCH_HINT,
        below=TORCH_BELOW,
    ),
    Dependency(
        "torchaudio",
        "module",
        "torchaudio",
        False,
        "分離した bass.wav の保存（2.9 未満。--no-separate なら不要）",
        package="torchaudio",
        hint=TORCH_HINT,
        below=TORCH_BELOW,
    ),
    Dependency("soundfile", "module", "soundfile", False, "分離した bass.wav の保存など、音声の読み書き", package="soundfile"),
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
    get_version: Callable = importlib.metadata.version,
) -> CheckResult:
    """1つの依存を調べる。モジュールは読み込まず、見つかるか（below があれば版も）を見る。"""
    if dep.kind == "module":
        try:
            ok = find_module(dep.target) is not None
        except (ImportError, ValueError):
            ok = False
    else:
        ok = which(dep.target) is not None
    name = dep.name
    if ok and dep.below is not None:
        version = _installed_version(dep.package, get_version)
        match = re.match(r"(\d+)\.(\d+)", version or "")
        if match and (int(match[1]), int(match[2])) >= dep.below:
            ok = False
            name = f"{dep.name} {version}（未対応の版）"
    return CheckResult(name, ok, dep.required, dep.purpose, dep.hint)


def _installed_version(package: str, get_version: Callable) -> str | None:
    """インストール済みの版。メタデータがなければ None（版は判定しない）。"""
    try:
        return get_version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_checks(
    find_module: Callable = importlib.util.find_spec,
    which: Callable = shutil.which,
    python_version: tuple | None = None,
    get_version: Callable = importlib.metadata.version,
) -> list[CheckResult]:
    results = [check_python(python_version)]
    results.extend(check_dependency(d, find_module, which, get_version) for d in DEPENDENCIES)
    return results


def has_missing_required(results: list[CheckResult]) -> bool:
    return any(r.required and not r.ok for r in results)


def format_report(results: list[CheckResult]) -> str:
    lines = ["環境チェック（○: あり / ×: 見つからない・未対応の版）"]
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
        lines.append(f"警告: 任意の依存が見つからないか、未対応の版です（一部の機能が使えません）: {', '.join(missing_optional)}")
    return "\n".join(lines)
