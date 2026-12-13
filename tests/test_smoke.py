from bass_tab import MAX_FRET, STANDARD_TUNING
from bass_tab.cli import main


def test_standard_tuning_is_e_a_d_g():
    assert STANDARD_TUNING == (28, 33, 38, 43)
    assert MAX_FRET == 24


def test_cli_without_input_shows_help():
    assert main([]) == 0
