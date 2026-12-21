"""--dry-run のテスト。分離・音程検出・BPM検出はモックし、呼ばれないことを確認する。"""
import wave

import pytest

from bass_tab import cli


@pytest.fixture
def wav5(tmp_path):
    p = tmp_path / "five.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x01\x00" * 8000 * 5)
    return p


@pytest.fixture
def heavy(monkeypatch):
    """重い処理が呼ばれたら記録する。"""
    calls = []

    def fail(name):
        def f(*a, **kw):
            calls.append(name)
            raise AssertionError(f"{name} が呼ばれた")

        return f

    monkeypatch.setattr(cli, "separated_bass", fail("separate"))
    monkeypatch.setattr(cli, "transcribe", fail("transcribe"))
    monkeypatch.setattr(cli, "detect_tempo", fail("tempo"))
    return calls


def test_dry_run_runs_nothing_and_writes_nothing(wav5, tmp_path, heavy, capsys):
    out = tmp_path / "out.txt"
    assert cli.main([str(wav5), "-o", str(out), "--dry-run"]) == 0
    assert heavy == []
    assert not out.exists()
    err = capsys.readouterr().err
    assert "5.0 秒" in err
    assert str(out) in err
    assert "BPM=自動検出" in err
    assert "目安" in err


def test_dry_run_stdout_empty(wav5, heavy, capsys):
    assert cli.main([str(wav5), "--dry-run"]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "標準出力" in captured.err


def test_dry_run_missing_input_same_error(tmp_path, heavy, capsys):
    missing = tmp_path / "none.wav"
    normal = cli.main([str(missing)])
    capsys.readouterr()
    assert cli.main([str(missing), "--dry-run"]) == normal == cli.EXIT_INPUT_FILE
    assert "エラー" in capsys.readouterr().err


def test_dry_run_output_conflict_same_error(wav5, tmp_path, heavy, capsys):
    out = tmp_path / "out.txt"
    out.write_text("old")
    assert cli.main([str(wav5), "-o", str(out), "--dry-run"]) == cli.EXIT_OUTPUT_DEST
    assert "エラー" in capsys.readouterr().err
    assert out.read_text() == "old"
    # --force なら通る（上書きもしない）
    assert cli.main([str(wav5), "-o", str(out), "--dry-run", "--force"]) == 0
    assert out.read_text() == "old"


def test_dry_run_quiet_still_shows_errors(tmp_path, heavy, capsys):
    code = cli.main([str(tmp_path / "none.wav"), "--dry-run", "--quiet"])
    assert code == cli.EXIT_INPUT_FILE
    assert "エラー" in capsys.readouterr().err


def test_dry_run_quiet_hides_summary(wav5, heavy, capsys):
    assert cli.main([str(wav5), "--dry-run", "--quiet"]) == 0
    assert capsys.readouterr().err == ""


def test_dry_run_batch(wav5, tmp_path, heavy, capsys):
    out_dir = tmp_path / "outs"
    out_dir.mkdir()
    second = tmp_path / "second.wav"
    second.write_bytes(wav5.read_bytes())
    assert cli.main([str(wav5), str(second), "-o", str(out_dir), "--dry-run"]) == 0
    assert heavy == []
    assert list(out_dir.iterdir()) == []
