import random

import pytest

from bass_tab import cli
from bass_tab.grid_check import MIN_NOTES_FOR_GRID_CHECK, suggest_grid

BPM = 120.0  # 1拍 = 0.5秒

TRIPLETS = (0, 1 / 3, 2 / 3)
SIXTEENTHS = (0, 0.25, 0.5, 0.75)


def _starts(pattern, beats=16):
    """拍内の位置の並びを、``beats`` 拍ぶんの開始時刻（秒）にする。"""
    return [(b + p) * 60.0 / BPM for b in range(beats) for p in pattern]


@pytest.mark.parametrize("pattern", [TRIPLETS, (0, 2 / 3)])
def test_triplet_feel_on_grid_16_suggests_12(pattern):
    assert suggest_grid(_starts(pattern), BPM, 16) == 12
    assert suggest_grid(_starts(pattern), BPM, 12) is None


def test_sixteenths_on_grid_12_suggests_16():
    assert suggest_grid(_starts(SIXTEENTHS), BPM, 12) == 16
    assert suggest_grid(_starts(SIXTEENTHS), BPM, 16) is None


def test_detected_beats_are_used_as_reference():
    beats = [1.0 + i * 0.5 for i in range(16)]
    starts = [t + 1.0 for t in _starts(TRIPLETS)]
    assert suggest_grid(starts, BPM, 16, beat_times=beats) == 12


@pytest.mark.parametrize("pattern", [(0,), (0, 0.5), (0.5,)])
def test_quarters_and_eighths_on_grid_16_do_not_warn(pattern):
    assert suggest_grid(_starts(pattern, 32), BPM, 16) is None


def test_quarters_on_grid_12_do_not_warn():
    assert suggest_grid(_starts((0,), 32), BPM, 12) is None


@pytest.mark.parametrize("grid", [12, 16])
def test_uniformly_random_notes_do_not_warn(grid):
    for seed in range(50):
        rng = random.Random(seed)
        starts = [rng.uniform(0, 30) for _ in range(64)]
        assert suggest_grid(starts, BPM, grid) is None


@pytest.mark.parametrize("shift", [-1 / 12, -0.04, 0.04, 1 / 12])
def test_constant_beat_error_does_not_warn_for_sixteenths(shift):
    starts = [t + shift * 60.0 / BPM for t in _starts(SIXTEENTHS)]
    assert suggest_grid(starts, BPM, 16) is None


def test_too_few_notes_and_grid_8_are_not_judged():
    starts = _starts(TRIPLETS)
    assert suggest_grid(starts[: MIN_NOTES_FOR_GRID_CHECK - 1], BPM, 16) is None
    assert suggest_grid(starts[:MIN_NOTES_FOR_GRID_CHECK], BPM, 16) == 12
    assert suggest_grid(starts, BPM, 8) is None


def test_grid_unusable_with_time_signature_is_not_suggested():
    # 3/16 は grid 12 で小節を等分できない
    assert suggest_grid(_starts(TRIPLETS), BPM, 16, beats_per_bar=3, beat_unit=16) is None


def _run(tmp_path, capsys, pattern, extra, name="out.txt"):
    csv = tmp_path / "notes.csv"
    rows = [f"{t},{t + 0.1},40" for t in _starts(pattern)]
    csv.write_text("\n".join(["start,end,midi", *rows]) + "\n", encoding="utf-8")
    out = tmp_path / name
    code = cli.main(["--from-notes", str(csv), "--bpm", "120", "-o", str(out), "--force", "--quiet", *extra])
    return code, out.read_bytes(), capsys.readouterr().err


@pytest.mark.parametrize("pattern, grid, suggested", [(TRIPLETS, "16", "12"), (SIXTEENTHS, "12", "16")])
def test_cli_warns_without_changing_output_or_exit_code(tmp_path, capsys, monkeypatch, pattern, grid, suggested):
    args = ["--first-beat", "0", "--grid", grid]
    code, output, err = _run(tmp_path, capsys, pattern, args)
    assert code == 0
    assert f"--grid {suggested} を試してください" in err

    monkeypatch.setattr(cli, "suggest_grid", lambda *a: None)
    assert _run(tmp_path, capsys, pattern, args)[:2] == (code, output)


@pytest.mark.parametrize("extra, name", [([], "out.txt"), (["--first-beat", "0"], "out.mid")])
def test_cli_does_not_judge_without_beat_position_or_for_midi(tmp_path, capsys, extra, name):
    code, _, err = _run(tmp_path, capsys, TRIPLETS, extra, name)
    assert code == 0
    assert "を試してください" not in err
