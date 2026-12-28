"""bass-tab doctor のテスト。モデルや音源処理は呼ばれない。"""
import importlib.metadata
import re
import tomllib
from pathlib import Path
from unittest import mock

import pytest

from bass_tab import cli, doctor

ROOT = Path(__file__).resolve().parent.parent


def _all_found(name):
    return object()


def _which_found(name):
    return "/usr/bin/" + name


def _finder_missing(*missing):
    return lambda name: None if name in missing else object()


def _run_doctor_with(results):
    with mock.patch.object(doctor, "run_checks", lambda: results):
        return cli.main(["doctor"])


def test_all_present_exit_zero(capsys):
    code = _run_doctor_with(doctor.run_checks(_all_found, _which_found))
    out = capsys.readouterr().out
    assert code == 0
    assert "○ numpy" in out
    assert "すべて揃っています" in out


def test_missing_required_exits_nonzero(capsys):
    code = _run_doctor_with(doctor.run_checks(_finder_missing("librosa"), _which_found))
    out = capsys.readouterr().out
    assert code != 0
    assert "× librosa" in out
    assert 'pip install ".[ml]"' in out
    assert "必須の依存が足りません: librosa" in out


def test_missing_optional_warns_but_exit_zero(capsys):
    results = doctor.run_checks(_finder_missing("demucs"), lambda n: None)
    assert not doctor.has_missing_required(results)
    code = _run_doctor_with(results)
    out = capsys.readouterr().out
    assert code == 0
    assert "警告" in out and "demucs" in out and "ffmpeg" in out


def test_old_python_is_required_failure():
    results = doctor.run_checks(_all_found, _which_found, python_version=(3, 10, 0))
    assert doctor.has_missing_required(results)


def test_find_module_error_counts_as_missing():
    def boom(name):
        raise ImportError(name)

    assert doctor.check_dependency(doctor.DEPENDENCIES[0], boom, _which_found).ok is False


def test_doctor_does_not_touch_models_or_audio():
    with mock.patch("bass_tab.cli.separated_bass") as sep, mock.patch("bass_tab.cli.transcribe") as tr, mock.patch(
        "bass_tab.cli.detect_tempo"
    ) as tempo, mock.patch("bass_tab.cli.run_pipeline") as pipe:
        cli.main(["doctor"])
    for m in (sep, tr, tempo, pipe):
        m.assert_not_called()


def _extras():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return data["project"]["optional-dependencies"]


def _dist_name(spec):
    return re.split(r"[<>=!~\[;\s]", spec)[0]


def test_basic_pitch_is_separate_extra():
    optional = _extras()
    assert "basic-pitch" not in {_dist_name(s) for s in optional["ml"]}
    assert "numpy<2" not in optional["ml"]
    assert "basic-pitch" in {_dist_name(s) for s in optional["basic-pitch"]}
    assert "numpy<2" in optional["basic-pitch"]


def test_missing_basic_pitch_shows_its_extra():
    report = doctor.format_report(doctor.run_checks(_finder_missing("basic_pitch"), _which_found))
    assert 'pip install ".[basic-pitch]"' in report
    assert 'pip install ".[ml]"' not in report
    assert "Python 3.11 を推奨" in report


def test_dependency_list_matches_pyproject_extras():
    optional = _extras()
    extras = {_dist_name(spec) for key in ("ml", "basic-pitch") for spec in optional[key]}
    listed = {d.package for d in doctor.DEPENDENCIES if d.package}
    assert listed == extras
    assert all(d.package for d in doctor.DEPENDENCIES if d.kind == "module")


@pytest.mark.parametrize("name", ["torch", "torchaudio"])
@pytest.mark.parametrize("version,ok", [("2.8.0", True), ("2.8.0+cpu", True), ("2.9.0", False), ("2.10.1+cu128", False)])
def test_torch_version_limit(name, version, ok):
    results = doctor.run_checks(_all_found, _which_found, get_version=lambda p: version if p == name else "2.8.0")
    report = doctor.format_report(results)
    assert not doctor.has_missing_required(results)
    assert (f"× {name} {version}（未対応の版）" in report) is not ok
    assert (f"○ {name}（" in report) is ok


@pytest.mark.parametrize("name", ["torch", "torchaudio", "soundfile"])
def test_missing_separation_part_is_reported(name):
    report = doctor.format_report(doctor.run_checks(_finder_missing(name), _which_found))
    assert f"× {name}（" in report


def test_unknown_torch_version_is_not_rejected():
    def no_metadata(package):
        raise importlib.metadata.PackageNotFoundError(package)

    results = doctor.run_checks(_all_found, _which_found, get_version=no_metadata)
    assert all(r.ok for r in results)


def test_torch_limit_matches_pyproject_and_readme():
    limit = ".".join(map(str, doctor.TORCH_BELOW))
    specs = [f"torch<{limit}", f"torchaudio<{limit}"]
    assert set(specs) <= set(_extras()["ml"])
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f'pip install "{specs[0]}" "{specs[1]}" --index-url' in readme


def test_readme_mentions_doctor():
    assert "bass-tab doctor" in (ROOT / "README.md").read_text(encoding="utf-8")
