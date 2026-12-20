import pytest

from bass_tab.config import ConfigError, find_default_config, load_config, load_settings


def write(tmp_path, text, name="bass-tab.toml"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_load_valid(tmp_path):
    p = write(tmp_path, 'tuning = "B0,E1,A1,D2,G2"\nmax_fret = 20\ngrid = 12\ntime_signature = "6/8"\n')
    assert load_config(p) == {"tuning": "B0,E1,A1,D2,G2", "max_fret": 20, "grid": 12, "time_signature": "6/8"}


@pytest.mark.parametrize(
    "text, key",
    [
        ("colour = 1\n", "colour"),
        ('max_fret = "20"\n', "max_fret"),
        ("max_fret = 99\n", "max_fret"),
        ("max_fret = true\n", "max_fret"),
        ("grid = 7\n", "grid"),
        ("tuning = 5\n", "tuning"),
        ('tuning = "X9,Y"\n', "tuning"),
        ("strings = 7\n", "strings"),
        ("time_signature = 3\n", "time_signature"),
        ('tuning = "E1,A1,D2,G2"\nstrings = 5\n', "strings"),
        ("max_fret = \n", "書き方"),
    ],
)
def test_invalid(tmp_path, text, key):
    with pytest.raises(ConfigError, match=key):
        load_config(write(tmp_path, text))


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "none.toml")


def test_find_default_prefers_cwd(tmp_path):
    cwd, home = tmp_path / "c", tmp_path / "h"
    cwd.mkdir()
    home.mkdir()
    assert find_default_config(cwd, home) is None
    write(home, "grid = 8\n")
    assert find_default_config(cwd, home) == home / "bass-tab.toml"
    write(cwd, "grid = 16\n")
    assert find_default_config(cwd, home) == cwd / "bass-tab.toml"


def test_load_settings_none(tmp_path):
    assert load_settings(None, tmp_path, tmp_path) == ({}, None)
