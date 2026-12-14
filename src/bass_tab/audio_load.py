"""WAV の読み込みを1回に共有する。pYIN と音量ゲートが同じステムを何度もデコードしないようにする。"""
from __future__ import annotations

import importlib
import os
from typing import Any

SAMPLE_RATE = 22050  # ステムを読むサンプルレート（pYIN・RMS 共通）

_cache: dict[tuple[str, int, int, int], tuple[Any, int]] = {}


def load_mono(path: str | os.PathLike[str], sr: int = SAMPLE_RATE) -> tuple[Any, int]:
    """WAV をモノラルで読む。同じファイル（パス・更新時刻・サイズ・sr が同じ）は直近1件だけ使い回す。"""
    librosa = importlib.import_module("librosa")
    p = str(path)
    st = os.stat(p)
    key = (p, st.st_mtime_ns, st.st_size, sr)
    hit = _cache.get(key)
    if hit is not None:
        return hit
    clear_cache()  # 保持するのは1件だけ（長い曲のメモリを抱え込まない）
    loaded = librosa.load(p, sr=sr, mono=True)
    _cache[key] = loaded
    return loaded


def clear_cache() -> None:
    _cache.clear()
