"""to_text_tab の出力を、期待ファイル（tests/fixtures/snapshots/*.txt）と完全一致で比べる。

整形（桁揃え・小節線・休符・長音）が意図せず変わったら、このテストが差分つきで失敗する。

期待結果の更新手順（出力を意図して変えたとき）:
    1. `UPDATE_SNAPSHOTS=1 python -m pytest tests/test_export_snapshot.py` を実行する
       （期待ファイルが現在の出力で書き換わる）
    2. `git diff tests/fixtures/snapshots` で、差分が意図どおりか目で確認する
    3. 環境変数なしで再実行して通ることを確認し、期待ファイルもコミットする
入力のノート列は tests/fixtures/snapshot_notes.py にある。
"""

from __future__ import annotations

import difflib
import os
from pathlib import Path

import pytest

from bass_tab.export import to_text_tab
from tests.fixtures.snapshot_notes import NOTES_4STRING, NOTES_5STRING

SNAPSHOT_DIR = Path(__file__).parent / "fixtures" / "snapshots"
NAMES_5 = ["G", "D", "A", "E", "B"]

# 名前 → (ノート列, to_text_tab のキーワード引数)
CASES = {
    "4string_120_4-4_grid16_w80": (NOTES_4STRING, dict(bpm=120, max_width=80)),
    "4string_90_3-4_grid12_w60": (
        NOTES_4STRING,
        dict(bpm=90, beats_per_bar=3, grid=12, max_width=60),
    ),
    "4string_140_4-4_grid8_w40_duration": (
        NOTES_4STRING,
        dict(bpm=140, grid=8, max_width=40, show_duration=True),
    ),
    "5string_120_4-4_grid16_w60": (
        NOTES_5STRING,
        dict(bpm=120, max_width=60, string_names=NAMES_5, tuning=(23, 28, 33, 38, 43)),
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_text_tab_matches_snapshot(name):
    notes, kwargs = CASES[name]
    actual = to_text_tab(notes, **kwargs)
    path = SNAPSHOT_DIR / (name + ".txt")
    if os.environ.get("UPDATE_SNAPSHOTS") == "1":
        path.write_text(actual, encoding="utf-8")
    if not path.exists():
        pytest.fail(f"期待ファイルがありません: {path}（UPDATE_SNAPSHOTS=1 で生成してください）")
    expected = path.read_text(encoding="utf-8")
    if actual != expected:
        diff = "\n".join(
            difflib.unified_diff(expected.splitlines(), actual.splitlines(), "expected", "actual", lineterm="")
        )
        pytest.fail("スナップショットと一致しません: " + name + "\n" + diff)


def test_snapshots_cover_four_and_five_strings():
    four = to_text_tab(NOTES_4STRING, bpm=120)
    five = to_text_tab(NOTES_5STRING, bpm=120, string_names=NAMES_5, tuning=(23, 28, 33, 38, 43))
    assert len([ln for ln in four.splitlines() if ln[:2] == "E|"]) > 0
    assert any(ln.startswith("B|") for ln in five.splitlines())
    assert not any(ln.startswith("B|") for ln in four.splitlines())
