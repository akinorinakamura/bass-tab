import pytest

from bass_tab import cli, debug_output
from bass_tab.models import Note

NOTES = [Note(0.0, 0.5, 33), Note(0.5, 0.5, 40), Note(1.0, 0.5, 52), Note(1.5, 0.5, 57)]


@pytest.fixture
def base(tmp_path, monkeypatch):
    """ホーム・カレントを空のディレクトリにして、実環境の設定ファイルを読まないようにする。"""
    home = tmp_path / "home"
    cwd = tmp_path / "cwd"
    home.mkdir()
    cwd.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(cwd)
    csv = tmp_path / "n.csv"
    debug_output.write_notes_clean(csv, NOTES)
    return ["--from-notes", str(csv), "--bpm", "100", "-q"]


def run(base, tmp_path, *extra, name="o.txt"):
    out = tmp_path / name
    code = cli.main([*base, *extra, "-o", str(out)])
    return code, (out.read_text(encoding="utf-8") if out.exists() else None)


def cfg(tmp_path, text):
    p = tmp_path / "my.toml"
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_no_config_same_as_before(base, tmp_path):
    code, text = run(base, tmp_path)
    assert code == 0 and text


def test_config_values_applied(base, tmp_path):
    _, plain = run(base, tmp_path, name="a.txt")
    _, explicit = run(base, tmp_path, "--max-fret", "12", "--grid", "8", name="b.txt")
    path = cfg(tmp_path, "max_fret = 12\ngrid = 8\n")
    code, text = run(base, tmp_path, "--config", path, name="c.txt")
    assert code == 0 and text == explicit and text != plain


def test_cli_overrides_config(base, tmp_path):
    _, expected = run(base, tmp_path, "--max-fret", "24", name="a.txt")
    path = cfg(tmp_path, "max_fret = 12\n")
    code, text = run(base, tmp_path, "--config", path, "--max-fret", "24", name="b.txt")
    assert code == 0 and text == expected


def test_cli_tuning_overrides_config_strings(base, tmp_path):
    path = cfg(tmp_path, "strings = 5\n")
    _, expected = run(base, tmp_path, "--tuning", "E1,A1,D2,G2", name="a.txt")
    code, text = run(base, tmp_path, "--config", path, "--tuning", "E1,A1,D2,G2", name="b.txt")
    assert code == 0 and text == expected


def test_cwd_config_found(base, tmp_path, monkeypatch):
    _, explicit = run(base, tmp_path, "--grid", "8", name="a.txt")
    (tmp_path / "cwd" / "bass-tab.toml").write_text("grid = 8\n", encoding="utf-8")
    code, text = run(base, tmp_path, name="b.txt")
    assert code == 0 and text == explicit


@pytest.mark.parametrize(
    "text, key",
    [
        ("unknown = 1\n", "unknown"),
        ('max_fret = "x"\n', "max_fret"),
        ("grid = 7\n", "grid"),
        ("max_span = 0\n", "max_span"),
        ('time_signature = "3/5"\n', "time_signature"),
    ],
)
def test_invalid_config_exits_nonzero(base, tmp_path, capsys, text, key):
    code, _ = run(base, tmp_path, "--config", cfg(tmp_path, text))
    assert code == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert key in err and "エラー" in err and "Traceback" not in err


def test_missing_explicit_config(base, tmp_path, capsys):
    code, _ = run(base, tmp_path, "--config", str(tmp_path / "none.toml"))
    assert code == cli.EXIT_USAGE
    assert "設定ファイル" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "abc", "25"])
def test_invalid_max_span_exits_with_message(base, tmp_path, capsys, value):
    with pytest.raises(SystemExit) as e:
        run(base, tmp_path, "--max-span", value)
    assert e.value.code != 0
    err = capsys.readouterr().err
    assert "max-span" in err and "Traceback" not in err


def test_max_span_from_config_same_as_option(base, tmp_path):
    _, explicit = run(base, tmp_path, "--max-span", "3", name="a.txt")
    code, text = run(base, tmp_path, "--config", cfg(tmp_path, "max_span = 3\n"), name="b.txt")
    assert code == 0 and text == explicit
