"""README の使い方と cli.py の定義がずれていないことを確認する。"""

import argparse
import re
from pathlib import Path
from unittest import mock

from bass_tab import cli

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")


def _option_strings() -> list[str]:
    """cli.py の ArgumentParser に渡される全オプション名（--xxx と -x）を集める。"""
    captured: list[argparse.ArgumentParser] = []
    original = argparse.ArgumentParser.parse_args

    def spy(self, *a, **k):
        captured.append(self)
        raise SystemExit(0)

    with mock.patch.object(argparse.ArgumentParser, "parse_args", spy):
        try:
            cli.main([])
        except SystemExit:
            pass
    assert original is not None
    assert captured, "ArgumentParser を取得できませんでした"
    names: list[str] = []
    for action in captured[0]._actions:
        names.extend(s for s in action.option_strings if s not in ("-h", "--help"))
    return names


def test_readme_has_usage_section():
    assert "## 使い方" in README
    assert "bass-tab input.wav -o out.txt" in README


def test_all_cli_options_are_documented():
    options = _option_strings()
    assert "--bpm" in options and "--max-size-mb" in options
    missing = [o for o in options if o not in README]
    assert not missing, f"README に書かれていないオプション: {missing}"


def test_supported_input_formats_are_documented():
    from bass_tab.audio_input import AUDIO_EXTENSIONS

    assert AUDIO_EXTENSIONS == (".wav", ".flac", ".ogg", ".mp3")
    missing = [e for e in AUDIO_EXTENSIONS if e not in README]
    assert not missing, f"README に書かれていない対応形式: {missing}"


def test_exit_codes_are_documented():
    codes = [
        cli.EXIT_UNEXPECTED,
        cli.EXIT_USAGE,
        cli.EXIT_INPUT_FILE,
        cli.EXIT_OUTPUT_DEST,
        cli.EXIT_PROCESSING_FAILED,
    ]
    assert codes == [1, 2, 3, 4, 5]
    codes.append(cli.EXIT_VERIFY_PROBLEMS)
    # SIGHUP(1) と SIGTERM(15) で中断したときは 128+シグナル番号
    codes += [129, cli.EXIT_INTERRUPTED, 143]
    for code in [0, *codes]:
        assert re.search(rf"^\| {code} \|", README, re.MULTILINE), code
    # 表にある終了コードは、実装で定義したものだけ
    documented = {int(m) for m in re.findall(r"^\| (\d+) \|", README, re.MULTILINE)}
    assert documented == {0, *codes}


def test_readme_states_privacy_notes():
    assert "自分で用意した音源だけ" in README
    assert "外部に送信しません" in README
