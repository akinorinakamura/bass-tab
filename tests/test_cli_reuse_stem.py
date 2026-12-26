import json
import os
import wave
from pathlib import Path

import pytest

from bass_tab import cli, separate
from bass_tab.debug_output import find_reusable_stem, format_summary, make_stem_meta
from bass_tab.models import Note
from bass_tab.tempo import Tempo


def _write_wav(path: Path, frames: int = 800) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * frames)


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "song.wav"
    _write_wav(p)
    return p


@pytest.fixture
def tmp_root(tmp_path, monkeypatch):
    root = tmp_path / "tmproot"
    root.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(root))
    return root


@pytest.fixture
def mocks(monkeypatch):
    calls = {"separate": 0, "transcribed": []}

    def fake_separate(wav_path, work_dir, max_size_bytes=0):
        calls["separate"] += 1
        out = Path(work_dir) / "bass.wav"
        _write_wav(out)  # 再利用の検証に通る、読める WAV
        return out

    def fake_transcribe(p, max_size_bytes=None, raw_out=None, engine=None, **kw):
        calls["transcribed"].append(Path(p))
        return [Note(start=0.0, duration=0.5, midi=33)]

    monkeypatch.setattr(separate, "separate_bass", fake_separate)
    monkeypatch.setattr(cli, "transcribe", fake_transcribe)
    monkeypatch.setattr(cli, "detect_tempo", lambda p, max_size_bytes=None: Tempo(100.0, 0.0))
    monkeypatch.setattr(cli, "measure_rms", lambda p: ([1.0] * 10, 0.1))
    return calls


def _run(wav, d, *extra):
    return cli.main([str(wav), "--debug-dir", str(d), "-o", str(d.parent / "o.txt"), "--force", *extra])


def test_reuse_skips_separation_and_passes_saved_stem(wav, tmp_path, tmp_root, mocks, capsys):
    d = tmp_path / "dbg"
    assert _run(wav, d) == 0
    assert mocks["separate"] == 1
    capsys.readouterr()
    assert _run(wav, d, "--reuse-stem") == 0
    assert mocks["separate"] == 1  # 分離は呼ばれない
    assert mocks["transcribed"][-1] == d / "bass.wav"
    assert "分離をスキップ" in capsys.readouterr().err
    assert list(tmp_root.iterdir()) == []


def test_reuse_works_without_force_on_existing_debug_dir(wav, tmp_path, tmp_root, mocks):
    d = tmp_path / "dbg"
    assert cli.main([str(wav), "--debug-dir", str(d)]) == 0
    assert cli.main([str(wav), "--debug-dir", str(d), "--reuse-stem"]) == 0
    assert mocks["separate"] == 1


def test_without_reuse_flag_separates_again(wav, tmp_path, tmp_root, mocks):
    d = tmp_path / "dbg"
    assert _run(wav, d) == 0
    assert _run(wav, d) == 0
    assert mocks["separate"] == 2


@pytest.mark.parametrize("change", ["size", "mtime"])
def test_changed_input_is_not_reused(wav, tmp_path, tmp_root, mocks, capsys, change):
    d = tmp_path / "dbg"
    assert _run(wav, d) == 0
    capsys.readouterr()
    if change == "size":
        _write_wav(wav, frames=1600)
    else:
        st = wav.stat()
        os.utime(wav, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    assert _run(wav, d, "--reuse-stem") == 0
    assert mocks["separate"] == 2
    err = capsys.readouterr().err
    assert "警告" in err and "再利用できない" in err
    assert "分離をスキップ" not in err


def test_changed_range_is_not_reused(wav, tmp_path, tmp_root, mocks):
    d = tmp_path / "dbg"
    assert _run(wav, d) == 0
    assert _run(wav, d, "--reuse-stem", "--start", "0.01") == 0
    assert mocks["separate"] == 2


def test_missing_stem_falls_back_to_separation(wav, tmp_path, tmp_root, mocks, capsys):
    d = tmp_path / "dbg"
    assert _run(wav, d) == 0
    (d / "bass.wav").unlink()
    assert _run(wav, d, "--reuse-stem") == 0
    assert mocks["separate"] == 2
    assert "警告" in capsys.readouterr().err


def test_empty_debug_dir_falls_back_to_separation(wav, tmp_path, tmp_root, mocks):
    d = tmp_path / "dbg"
    d.mkdir()
    assert _run(wav, d, "--reuse-stem") == 0
    assert mocks["separate"] == 1
    assert (d / "stem_meta.json").exists()


def test_corrupt_stem_falls_back_to_separation(wav, tmp_path, tmp_root, mocks, capsys):
    d = tmp_path / "dbg"
    assert _run(wav, d) == 0
    (d / "bass.wav").write_bytes(b"not a wav")
    assert _run(wav, d, "--reuse-stem") == 0
    assert mocks["separate"] == 2
    assert "壊れています" in capsys.readouterr().err
    assert find_reusable_stem(d, make_stem_meta(wav))[0] == d / "bass.wav"  # 分離し直して保存し直した


def test_corrupt_meta_falls_back_to_separation(wav, tmp_path, tmp_root, mocks):
    d = tmp_path / "dbg"
    assert _run(wav, d) == 0
    (d / "stem_meta.json").write_text("{broken", encoding="utf-8")
    assert _run(wav, d, "--reuse-stem") == 0
    assert mocks["separate"] == 2


def test_reuse_stem_requires_debug_dir(wav, tmp_path, tmp_root, mocks, capsys):
    assert cli.main([str(wav), "--reuse-stem"]) == cli.EXIT_USAGE
    assert "--debug-dir" in capsys.readouterr().err
    assert mocks["separate"] == 0


def test_reuse_stem_with_no_separate_is_usage_error(wav, tmp_path, tmp_root, mocks, capsys):
    d = tmp_path / "dbg"
    assert cli.main([str(wav), "--debug-dir", str(d), "--reuse-stem", "--no-separate"]) == cli.EXIT_USAGE
    assert "--no-separate" in capsys.readouterr().err
    assert not d.exists()


def test_no_separate_run_does_not_leave_reusable_meta(wav, tmp_path, tmp_root, mocks):
    d = tmp_path / "dbg"
    assert _run(wav, d) == 0
    assert (d / "stem_meta.json").exists()
    assert _run(wav, d, "--no-separate") == 0  # bass.wav が入力そのものに置き換わる
    assert not (d / "stem_meta.json").exists()
    assert _run(wav, d, "--reuse-stem") == 0
    assert mocks["separate"] == 2  # 再利用されず分離し直した


@pytest.mark.parametrize("name", ["bass.wav", "stem_meta.json", "notes_clean.json"])
@pytest.mark.parametrize("force", [[], ["--force"]])
def test_preview_on_debug_file_is_rejected_before_separation(wav, tmp_path, tmp_root, mocks, capsys, name, force):
    d = tmp_path / "dbg"
    assert cli.main([str(wav), "--debug-dir", str(d)]) == 0
    before = {n: (d / n).read_bytes() for n in ("bass.wav", "stem_meta.json")}
    capsys.readouterr()
    args = [str(wav), "--debug-dir", str(d), "--reuse-stem", "--preview", str(d / name), *force]
    assert cli.main(args) == cli.EXIT_OUTPUT_DEST
    assert mocks["separate"] == 1
    assert len(mocks["transcribed"]) == 1
    assert {n: (d / n).read_bytes() for n in before} == before
    # --force がないときは、先に「既にファイルがあります」の検査で止まる
    assert ("デバッグ用ファイル" if force else "既にファイル") in capsys.readouterr().err


def test_preview_on_not_yet_created_debug_file_is_rejected(wav, tmp_path, tmp_root, mocks, capsys):
    d = tmp_path / "dbg"
    d.mkdir()
    args = [str(wav), "--debug-dir", str(d), "--preview", str(d / "bass.wav")]
    assert cli.main(args) == cli.EXIT_OUTPUT_DEST
    assert mocks["separate"] == 0
    assert list(d.iterdir()) == []
    assert "デバッグ用ファイル" in capsys.readouterr().err


def test_summary_mentions_skip_only_when_reused():
    base = dict(note_count=1, unplayable_count=0, bpm=100.0, bpm_auto=True)
    assert "分離をスキップ" in format_summary(**base, stem_reused=True)
    assert "分離をスキップ" not in format_summary(**base)


def test_meta_has_model_and_version(wav):
    meta = make_stem_meta(wav)
    assert meta["model"] == separate.MODEL_NAME
    assert isinstance(meta["version"], int)


@pytest.mark.parametrize("meta", [None, "{broken", "[1, 2]", '{"name": "my project"}'])
def test_reuse_stem_keeps_user_files_without_tool_meta(wav, tmp_path, tmp_root, mocks, capsys, meta):
    d = tmp_path / "recordings"
    d.mkdir()
    _write_wav(d / "bass.wav", frames=123)  # 利用者自身の録音
    if meta is not None:
        (d / "stem_meta.json").write_text(meta, encoding="utf-8")
    before = {p.name: p.read_bytes() for p in d.iterdir()}
    assert cli.main([str(wav), "--debug-dir", str(d), "--reuse-stem"]) == cli.EXIT_OUTPUT_DEST
    assert mocks["separate"] == 0
    assert mocks["transcribed"] == []
    assert {p.name: p.read_bytes() for p in d.iterdir()} == before
    assert "--force" in capsys.readouterr().err


@pytest.mark.parametrize("change", ["input", "model"])
def test_reuse_stem_overwrites_own_debug_dir_without_force(wav, tmp_path, tmp_root, mocks, change):
    d = tmp_path / "dbg"
    assert cli.main([str(wav), "--debug-dir", str(d)]) == 0
    if change == "input":
        _write_wav(wav, frames=1600)
    else:
        meta = dict(make_stem_meta(wav), model="old-model")
        (d / "stem_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert cli.main([str(wav), "--debug-dir", str(d), "--reuse-stem"]) == 0
    assert mocks["separate"] == 2
    assert find_reusable_stem(d, make_stem_meta(wav))[0] == d / "bass.wav"


def test_reuse_stem_after_no_separate_requires_force(wav, tmp_path, tmp_root, mocks):
    d = tmp_path / "dbg"
    assert cli.main([str(wav), "--debug-dir", str(d), "--no-separate"]) == 0
    assert cli.main([str(wav), "--debug-dir", str(d), "--reuse-stem"]) == cli.EXIT_OUTPUT_DEST
    assert mocks["separate"] == 0
    assert cli.main([str(wav), "--debug-dir", str(d), "--reuse-stem", "--force"]) == 0
    assert mocks["separate"] == 1


def _saved_stem(d, meta):
    d.mkdir()
    _write_wav(d / "bass.wav")
    (d / "stem_meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_different_model_not_reused(wav, tmp_path):
    d = tmp_path / "dbg"
    _saved_stem(d, dict(make_stem_meta(wav), model="old-model"))
    stem, reason = find_reusable_stem(d, make_stem_meta(wav))
    assert stem is None and "モデル" in reason


def test_old_format_meta_not_reused(wav, tmp_path):
    d = tmp_path / "dbg"
    st = os.stat(wav)
    _saved_stem(d, dict(size=st.st_size, mtime_ns=st.st_mtime_ns, start=None, end=None))
    stem, reason = find_reusable_stem(d, make_stem_meta(wav))
    assert stem is None and reason


def test_non_dict_meta_not_reused(wav, tmp_path):
    d = tmp_path / "dbg"
    _saved_stem(d, [1, 2])
    assert find_reusable_stem(d, make_stem_meta(wav))[0] is None
