import pytest

from bass_tab import cli, debug_output
from bass_tab.models import Note

NOTES = [Note(start=0.0, duration=0.5, midi=33), Note(start=0.5, duration=0.25, midi=40)]


@pytest.fixture
def forbidden(monkeypatch):
    """分離・検出・テンポ検出が呼ばれたら失敗させる。"""

    def boom(*a, **kw):
        raise AssertionError("--from-notes では呼ばれないはず")

    monkeypatch.setattr(cli, "separated_bass", boom)
    monkeypatch.setattr(cli, "transcribe", boom)
    monkeypatch.setattr(cli, "detect_tempo", boom)


@pytest.fixture
def notes_csv(tmp_path):
    p = tmp_path / "notes_clean.csv"
    debug_output.write_notes_clean(p, NOTES)
    return p


def test_round_trip_csv(notes_csv):
    assert debug_output.read_notes_csv(notes_csv) == NOTES


def test_from_notes_matches_normal_run(notes_csv, tmp_path, forbidden):
    out = tmp_path / "out.txt"
    assert cli.main(["--from-notes", str(notes_csv), "--bpm", "100", "-o", str(out), "-q"]) == 0
    expected = cli.to_text_tab(
        *_fingering(), bpm=100.0, offset=0.0, beat_times=[], beats_per_bar=4, beat_unit=4, bpm_auto=False
    )
    assert out.read_text(encoding="utf-8") == expected


def _fingering():
    r = cli.assign_fingering(NOTES)
    return r.assignments, r.unplayable


def test_input_and_from_notes_conflict(notes_csv, tmp_path, forbidden, capsys):
    assert cli.main(["a.wav", "--from-notes", str(notes_csv), "--bpm", "100"]) == cli.EXIT_INVALID_INPUT
    assert "同時" in capsys.readouterr().err


def test_bpm_required(notes_csv, forbidden, capsys):
    assert cli.main(["--from-notes", str(notes_csv)]) == cli.EXIT_INVALID_INPUT
    assert "--bpm" in capsys.readouterr().err


def test_missing_and_non_csv_and_parent_refs(tmp_path, forbidden, capsys):
    txt = tmp_path / "n.txt"
    txt.write_text("x")
    for path in (tmp_path / "none.csv", txt, tmp_path / ".." / "x.csv"):
        assert cli.main(["--from-notes", str(path), "--bpm", "100"]) == cli.EXIT_INVALID_INPUT
        assert "エラー" in capsys.readouterr().err


@pytest.mark.parametrize(
    "content",
    [
        "start,end\n0.0,0.5\n",
        "start,end,midi\n-0.5,0.5,33\n",
        "start,end,midi\n0.5,0.2,33\n",
        "start,end,midi\nabc,0.5,33\n",
        "start,end,midi\n0.0,0.5,300\n",
    ],
)
def test_bad_csv_rejected(tmp_path, forbidden, capsys, content):
    p = tmp_path / "bad.csv"
    p.write_text(content, encoding="utf-8")
    assert cli.main(["--from-notes", str(p), "--bpm", "100"]) == cli.EXIT_INVALID_INPUT
    assert "エラー" in capsys.readouterr().err


def test_output_same_as_notes_csv_rejected(notes_csv, forbidden):
    code = cli.main(["--from-notes", str(notes_csv), "--bpm", "100", "-o", str(notes_csv), "--force"])
    assert code == cli.EXIT_INVALID_INPUT


def test_hard_passage_warning_on_stderr_not_in_tab(notes_csv, tmp_path, forbidden, monkeypatch, capsys):
    from bass_tab.fingering import HardPassage

    monkeypatch.setattr(cli, "find_hard_passages", lambda assignments: [HardPassage(5.0, "shift", 7)])
    assert cli.main(["--from-notes", str(notes_csv), "--bpm", "120"]) == 0
    loud = capsys.readouterr()
    assert "弾きにくい" in loud.err and "1 件" in loud.err and "3" in loud.err  # 5秒 / 2秒 → 3小節目
    assert "弾きにくい" not in loud.out
    assert cli.main(["--from-notes", str(notes_csv), "--bpm", "120", "-q"]) == 0
    quiet = capsys.readouterr()
    assert "弾きにくい" not in quiet.err
    assert quiet.out == loud.out


def test_no_hard_passage_no_warning(notes_csv, forbidden, capsys):
    assert cli.main(["--from-notes", str(notes_csv), "--bpm", "120"]) == 0
    assert "弾きにくい" not in capsys.readouterr().err


def test_output_mid(notes_csv, tmp_path, forbidden):
    out = tmp_path / "out.mid"
    args = ["--from-notes", str(notes_csv), "--bpm", "90", "-o", str(out), "-q"]
    assert cli.main(args) == 0
    data = out.read_bytes()
    assert data[:4] == b"MThd"
    assert round(60_000_000 / 90).to_bytes(3, "big") in data
    assert cli.main(args) == cli.EXIT_INVALID_INPUT
    assert out.read_bytes() == data  # --force なしでは上書きしない
    assert cli.main([*args, "--force"]) == 0


def test_output_mid_no_notes_is_error(tmp_path, forbidden):
    csv = tmp_path / "empty.csv"
    debug_output.write_notes_clean(csv, [])
    out = tmp_path / "out.mid"
    assert cli.main(["--from-notes", str(csv), "--bpm", "90", "-o", str(out), "-q"]) == cli.EXIT_UNEXPECTED
    assert not out.exists()


def _write_csv(path, rows):
    path.write_text("start,end,midi\n" + "".join(f"{r}\n" for r in rows), encoding="utf-8")


def test_huge_time_rejected(tmp_path, forbidden, capsys):
    p = tmp_path / "n.csv"
    _write_csv(p, ["1e9,1000000001,40"])
    assert cli.main(["--from-notes", str(p), "--bpm", "100", "-q"]) == cli.EXIT_INVALID_INPUT
    assert "大きすぎ" in capsys.readouterr().err


def test_too_many_rows_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(debug_output, "MAX_NOTE_ROWS", 2)
    p = tmp_path / "n.csv"
    _write_csv(p, ["0,1,40", "1,2,40", "2,3,40"])
    with pytest.raises(debug_output.InputValidationError, match="行数"):
        debug_output.read_notes_csv(p)
