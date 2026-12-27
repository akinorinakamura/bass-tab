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
        *_fingering(), bpm=100.0, offset=0.0, beat_times=[], beats_per_bar=4, beat_unit=4, bpm_auto=False,
        bpm_manual=True,
    )
    assert out.read_text(encoding="utf-8") == expected


def _fingering():
    r = cli.assign_fingering(NOTES)
    return r.assignments, r.unplayable


def test_input_and_from_notes_conflict(notes_csv, tmp_path, forbidden, capsys):
    assert cli.main(["a.wav", "--from-notes", str(notes_csv), "--bpm", "100"]) == cli.EXIT_USAGE
    assert "同時" in capsys.readouterr().err


def test_bpm_required(notes_csv, forbidden, capsys):
    assert cli.main(["--from-notes", str(notes_csv)]) == cli.EXIT_USAGE
    assert "--bpm" in capsys.readouterr().err


def test_missing_and_non_csv_and_parent_refs(tmp_path, forbidden, capsys):
    txt = tmp_path / "n.txt"
    txt.write_text("x")
    for path in (tmp_path / "none.csv", txt, tmp_path / ".." / "x.csv"):
        assert cli.main(["--from-notes", str(path), "--bpm", "100"]) == cli.EXIT_INPUT_FILE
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
    assert cli.main(["--from-notes", str(p), "--bpm", "100"]) == cli.EXIT_INPUT_FILE
    assert "エラー" in capsys.readouterr().err


def test_output_same_as_notes_csv_rejected(notes_csv, forbidden):
    code = cli.main(["--from-notes", str(notes_csv), "--bpm", "100", "-o", str(notes_csv), "--force"])
    assert code == cli.EXIT_OUTPUT_DEST


def test_hard_passage_warning_on_stderr_not_in_tab(notes_csv, tmp_path, forbidden, monkeypatch, capsys):
    from bass_tab.fingering import HardPassage

    monkeypatch.setattr(cli, "find_hard_passages", lambda assignments: [HardPassage(5.0, "shift", 7)])
    assert cli.main(["--from-notes", str(notes_csv), "--bpm", "120"]) == 0
    loud = capsys.readouterr()
    assert "弾きにくい" in loud.err and "1 件" in loud.err and "3" in loud.err  # 5秒 / 2秒 → 3小節目
    assert "弾きにくい" not in loud.out
    assert cli.main(["--from-notes", str(notes_csv), "--bpm", "120", "-q"]) == 0
    quiet = capsys.readouterr()
    assert "弾きにくい" in quiet.err and "1 件" in quiet.err  # 警告は quiet でも出る
    assert "要約" not in quiet.err and quiet.err.count("\n") < loud.err.count("\n")
    assert quiet.out == loud.out


def test_quiet_without_hard_passages_stderr_empty(notes_csv, forbidden, capsys):
    assert cli.main(["--from-notes", str(notes_csv), "--bpm", "120", "-q"]) == 0
    assert capsys.readouterr().err == ""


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
    assert cli.main(args) == cli.EXIT_OUTPUT_DEST
    assert out.read_bytes() == data  # --force なしでは上書きしない
    assert cli.main([*args, "--force"]) == 0


def test_output_mid_no_notes_is_error(tmp_path, forbidden):
    csv = tmp_path / "empty.csv"
    debug_output.write_notes_clean(csv, [])
    out = tmp_path / "out.mid"
    assert cli.main(["--from-notes", str(csv), "--bpm", "90", "-o", str(out), "-q"]) == cli.EXIT_PROCESSING_FAILED
    assert not out.exists()


def _write_csv(path, rows):
    path.write_text("start,end,midi\n" + "".join(f"{r}\n" for r in rows), encoding="utf-8")


def test_huge_time_rejected(tmp_path, forbidden, capsys):
    p = tmp_path / "n.csv"
    _write_csv(p, ["1e9,1000000001,40"])
    assert cli.main(["--from-notes", str(p), "--bpm", "100", "-q"]) == cli.EXIT_INPUT_FILE
    assert "大きすぎ" in capsys.readouterr().err


def test_too_many_rows_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(debug_output, "MAX_NOTE_ROWS", 2)
    p = tmp_path / "n.csv"
    _write_csv(p, ["0,1,40", "1,2,40", "2,3,40"])
    with pytest.raises(debug_output.InputValidationError, match="行数"):
        debug_output.read_notes_csv(p)


@pytest.mark.parametrize(
    "sig, grid, ok",
    [("5/8", 12, False), ("7/8", 12, False), ("3/16", 8, False), ("3/4", 12, True), ("6/8", 12, True), ("4/4", 16, True)],
)
@pytest.mark.parametrize("from_notes", [True, False])
def test_time_signature_grid_combination(notes_csv, tmp_path, forbidden, capsys, sig, grid, ok, from_notes):
    if ok and not from_notes:
        pytest.skip("通常入力の正常系は test_cli_pipeline 側で確認")
    src = ["--from-notes", str(notes_csv)] if from_notes else [str(tmp_path / "a.wav")]
    argv = [*src, "--bpm", "100", "--time-signature", sig, "--grid", str(grid), "-q", "-o", str(tmp_path / "o.txt")]
    code = cli.main(argv)
    err = capsys.readouterr().err
    if ok:
        assert code == 0
    else:
        # forbidden により、分離・検出が呼ばれたら AssertionError で失敗する
        assert code == cli.EXIT_USAGE
        assert f"拍子 {sig}" in err and f"grid {grid}" in err and "使える grid は" in err


def _tab_rows(text):
    return [ln for ln in text.splitlines() if ln.startswith(("E|", "A|", "D|", "G|"))]


def test_width_wraps_from_notes_and_default_unchanged(notes_csv, tmp_path, forbidden):
    many = [Note(start=i * 0.5, duration=0.25, midi=33) for i in range(40)]
    debug_output.write_notes_clean(notes_csv, many)
    base = ["--from-notes", str(notes_csv), "--bpm", "100", "-q"]
    narrow, default, explicit = tmp_path / "n.txt", tmp_path / "d.txt", tmp_path / "e.txt"
    assert cli.main([*base, "-o", str(narrow), "--width", "40"]) == 0
    assert cli.main([*base, "-o", str(default)]) == 0
    assert cli.main([*base, "-o", str(explicit), "--width", "80"]) == 0
    rows = _tab_rows(narrow.read_text(encoding="utf-8"))
    assert rows and all(len(ln) <= 40 for ln in rows)
    assert default.read_text(encoding="utf-8") == explicit.read_text(encoding="utf-8")
    assert len(_tab_rows(default.read_text(encoding="utf-8"))) < len(rows)


@pytest.mark.parametrize("value", ["0", "-5", "abc", "19", "1.5"])
def test_width_invalid_exits_2(notes_csv, capsys, forbidden, value):
    with pytest.raises(SystemExit) as e:
        cli.main(["--from-notes", str(notes_csv), "--bpm", "100", "--width", value])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "--width" in err and "Traceback" not in err


def _frets(text):
    import re

    return [int(m) for row in _tab_rows(text) for m in re.findall(r"\d+", row[2:])]


def test_max_fret_limits_frets_and_reports_unplayable(tmp_path, forbidden, capsys):
    # 57 は 12 フレットまででは出せない（G 弦 12 フレット = 55 が上限）
    notes = [Note(0.0, 0.5, 33), Note(0.5, 0.5, 40), Note(1.0, 0.5, 52), Note(1.5, 0.5, 57)]
    csv = tmp_path / "n.csv"
    debug_output.write_notes_clean(csv, notes)
    out = tmp_path / "o.txt"
    assert cli.main(["--from-notes", str(csv), "--bpm", "100", "--max-fret", "12", "-o", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    frets = _frets(text)
    assert frets and max(frets) <= 12
    assert "割り当てできなかったノート数: 1" in capsys.readouterr().err
    assert cli.main(["--from-notes", str(csv), "--bpm", "100", "-o", str(tmp_path / "d.txt")]) == 0
    assert "割り当てできなかったノート数: 1" not in capsys.readouterr().err  # 既定(24)では出せる


def test_max_fret_24_same_as_default(notes_csv, tmp_path, forbidden):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    base = ["--from-notes", str(notes_csv), "--bpm", "100", "-q"]
    assert cli.main([*base, "-o", str(a)]) == 0
    assert cli.main([*base, "--max-fret", "24", "-o", str(b)]) == 0
    assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8")


@pytest.mark.parametrize("value", ["-1", "25", "abc"])
def test_max_fret_invalid_exits_2(notes_csv, capsys, forbidden, value):
    with pytest.raises(SystemExit) as e:
        cli.main(["--from-notes", str(notes_csv), "--bpm", "100", "--max-fret", value])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "--max-fret" in err and "Traceback" not in err


@pytest.mark.parametrize(
    "content, expected",
    [
        ("", ["空"]),
        ("start,end\n0.0,0.5\n", ["midi"]),
        ("end,midi\n0.5,33\n", ["start"]),
        ("start,end,midi\n0.0,0.5,33\nabc,0.5,33\n", ["3行目", "start"]),
        ("start,end,midi\n0.0,x,33\n", ["2行目", "end"]),
        ("start,end,midi\n0.0,0.5,1.5\n", ["2行目", "midi"]),
        ("start,end,midi\n0.5,0.5,33\n", ["2行目", "start"]),
        ("start,end,midi\n0.0,0.5,-3\n", ["2行目", "負"]),
        ("start,end,midi\n0.0,0.5\n", ["2行目"]),
    ],
)
def test_bad_csv_reports_line_and_column(tmp_path, forbidden, capsys, content, expected):
    p = tmp_path / "bad.csv"
    p.write_text(content, encoding="utf-8")
    assert cli.main(["--from-notes", str(p), "--bpm", "100"]) == cli.EXIT_INPUT_FILE
    err = capsys.readouterr().err
    assert all(e in err for e in expected)
    assert "Traceback" not in err


# --- JSON入力: bpm・拍子・調弦をJSONから既定値として使う ---

FIVE_STRING = (23, 28, 33, 38, 43)
LOW_B = [Note(start=0.0, duration=0.5, midi=24), Note(start=0.5, duration=0.5, midi=33)]


def _json(tmp_path, notes=LOW_B, bpm=90.0, bpb=3, unit=4, tuning=FIVE_STRING):
    from bass_tab.notes_io import NotesDocument, write_notes_json

    p = tmp_path / "n.json"
    write_notes_json(p, NotesDocument(list(notes), bpm, bpb, unit, tuning))
    return p


def test_json_tuning_bpm_time_signature_used_by_default(tmp_path, forbidden):
    p = _json(tmp_path)
    out = tmp_path / "out.txt"
    assert cli.main(["--from-notes", str(p), "-o", str(out), "-q"]) == 0
    text = out.read_text(encoding="utf-8")
    assert "BPM: 90" in text
    assert "拍子: 3/4" in text
    assert "B0" in text  # 5弦のTAB（低いBの弦がある）
    r = cli.assign_fingering(LOW_B, tuning=FIVE_STRING)
    assert not r.unplayable


def test_json_cli_values_override_with_warning(tmp_path, forbidden, capsys):
    p = _json(tmp_path, notes=NOTES)
    out = tmp_path / "out.txt"
    args = ["--from-notes", str(p), "--bpm", "120", "--time-signature", "4/4", "--tuning", "E1,A1,D2,G2"]
    assert cli.main([*args, "-o", str(out), "-q"]) == 0
    err = capsys.readouterr().err
    assert err.count("警告") == 3
    text = out.read_text(encoding="utf-8")
    assert "BPM: 120" in text
    assert "拍子: 4/4" in text


def test_json_matching_cli_values_no_warning(tmp_path, forbidden, capsys):
    p = _json(tmp_path, notes=NOTES, tuning=(28, 33, 38, 43), bpb=4)
    out = tmp_path / "out.txt"
    assert cli.main(["--from-notes", str(p), "--bpm", "90", "-o", str(out), "-q"]) == 0
    assert "警告" not in capsys.readouterr().err


def test_csv_still_requires_bpm_and_ignores_json_defaults(notes_csv, forbidden, capsys):
    assert cli.main(["--from-notes", str(notes_csv)]) == cli.EXIT_USAGE
    assert "--bpm" in capsys.readouterr().err


# --- --fold-octave（ノート入力） ---


def _run_notes(tmp_path, capsys, midis, kind, *extra):
    """midis のノートを CSV/JSON にして実行し、(TAB, 標準エラー出力) を返す。"""
    notes = [Note(start=i * 0.5, duration=0.5, midi=m) for i, m in enumerate(midis)]
    if kind == "csv":
        src = tmp_path / "fold.csv"
        debug_output.write_notes_clean(src, notes)
    else:
        src = _json(tmp_path, notes=notes, bpm=100.0, bpb=4, tuning=(28, 33, 38, 43))
    out = tmp_path / "fold.txt"
    assert cli.main(["--from-notes", str(src), "--bpm", "100", "-o", str(out), "--force", *extra]) == 0
    return out.read_text(encoding="utf-8"), capsys.readouterr().err


@pytest.mark.parametrize("kind", ["csv", "json"])
def test_fold_octave_from_notes(tmp_path, forbidden, capsys, kind):
    expected, _ = _run_notes(tmp_path, capsys, [34, 67], kind)
    folded, err = _run_notes(tmp_path, capsys, [22, 79], kind, "--fold-octave")
    assert folded == expected  # 22 → 34、79 → 67（音域 28〜67）
    assert "オクターブ補正: 2 音" in err  # 通知
    assert "オクターブ補正: 2件" in err  # 要約
    assert "割り当てできなかったノート数: 0" in err


def test_without_fold_octave_from_notes_unchanged(tmp_path, forbidden, capsys):
    _, err = _run_notes(tmp_path, capsys, [22, 79], "csv")
    assert "オクターブ補正" not in err
    assert "割り当てできなかったノート数: 2" in err


def test_fold_octave_from_notes_uses_max_fret(tmp_path, forbidden, capsys):
    expected, _ = _run_notes(tmp_path, capsys, [45], "csv", "--max-fret", "12")
    folded, err = _run_notes(tmp_path, capsys, [57], "csv", "--max-fret", "12", "--fold-octave")
    assert folded == expected  # 上限は 43 + 12 = 55
    assert "オクターブ補正: 1件" in err


@pytest.mark.parametrize("kind", ["csv", "json"])
def test_fold_octave_from_notes_with_transpose(tmp_path, forbidden, capsys, kind):
    # 28 → 移調で 27（音域外）→ 39。66 は移調後 65 で音域内（移調前にも動かさない）
    # 68 → 移調で 67（音域内）。移調前に折り返すと 55 になってしまう
    expected, _ = _run_notes(tmp_path, capsys, [39, 65, 67], kind)
    folded, err = _run_notes(tmp_path, capsys, [28, 66, 68], kind, "--fold-octave", "--transpose", "-1")
    assert _tab_rows(folded) == _tab_rows(expected)
    assert "オクターブ補正: 1 音" in err
    assert "オクターブ補正: 1件" in err
    assert "除きました" not in err
