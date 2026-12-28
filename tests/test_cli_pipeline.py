import math
import struct
import sys
import types
import wave
from pathlib import Path

import pytest

from bass_tab import audio_input, cli, separate
from bass_tab.separate import separate_bass as real_separate_bass  # モック前の本物を保持
from bass_tab.models import Note
from bass_tab.tempo import Tempo


def _write_sine_wav(path, amplitude, frames=800):
    """合成サイン波のモノラルWAV（amplitude は 0.0〜1.0。0 なら完全な無音）。"""
    data = b"".join(
        struct.pack("<h", int(amplitude * 32767 * math.sin(2 * math.pi * 440 * i / 8000))) for i in range(frames)
    )
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(data)
    return path


@pytest.fixture
def wav(tmp_path):
    return _write_sine_wav(tmp_path / "song.wav", 0.5)


@pytest.fixture
def tmp_root(tmp_path, monkeypatch):
    root = tmp_path / "tmproot"
    root.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(root))
    return root


@pytest.fixture
def mocks(monkeypatch):
    calls = {"bpm": 0, "export_bpm": None, "detected": 100.0}

    def fake_separate(wav_path, work_dir, max_size_bytes=0):
        out = Path(work_dir) / "bass.wav"
        out.write_bytes(b"x")
        return out

    def fake_detect(_, max_size_bytes=None):
        calls["bpm"] += 1
        calls["detect_max_size"] = max_size_bytes
        return Tempo(calls["detected"], calls.get("offset", 0.0))

    real_export = cli.to_text_tab

    def spy_export(*a, **kw):
        calls["export_bpm"] = kw.get("bpm")
        calls["export_offset"] = kw.get("offset")
        return real_export(*a, **kw)

    monkeypatch.setattr(separate, "separate_bass", fake_separate)
    def fake_transcribe(p, max_size_bytes=None, engine=None, **kw):
        calls["transcribe_max_size"] = max_size_bytes
        calls["engine"] = engine
        return [Note(start=0.0, duration=0.5, midi=33)]

    monkeypatch.setattr(cli, "transcribe", fake_transcribe)
    monkeypatch.setattr(cli, "detect_tempo", fake_detect)
    monkeypatch.setattr(cli, "to_text_tab", spy_export)
    return calls


def test_success_writes_tab_and_cleans_up(wav, tmp_path, tmp_root, mocks):
    out = tmp_path / "out.txt"
    assert cli.main([str(wav), "-o", str(out)]) == 0
    assert "|" in out.read_text(encoding="utf-8")
    assert mocks["export_bpm"] == 100.0
    assert list(tmp_root.iterdir()) == []


def test_no_notes_warns_on_stderr_but_exits_0(wav, tmp_path, tmp_root, mocks, monkeypatch, capsys):
    monkeypatch.setattr(cli, "transcribe", lambda p, max_size_bytes=None, engine=None, **kw: [])
    out = tmp_path / "out.txt"
    assert cli.main([str(wav), "-o", str(out), "--quiet"]) == 0
    assert cli.WARNING_NO_NOTES in capsys.readouterr().err
    assert out.exists()


@pytest.mark.parametrize("name,magic", [("song.flac", b"fLaC"), ("song.ogg", b"OggS")])
def test_flac_ogg_input_gives_same_tab_as_wav(wav, tmp_path, tmp_root, mocks, monkeypatch, name, magic):
    # 長さは偽の soundfile で返す（合成ファイルはヘッダーしか持たないため）
    info = types.SimpleNamespace(frames=8000, samplerate=8000)
    monkeypatch.setitem(sys.modules, "soundfile", types.SimpleNamespace(info=lambda p: info))
    src = tmp_path / name
    src.write_bytes(magic + b"\x00" * 64)  # 重いモデルはモック。検証を通るヘッダーだけ持つ合成ファイル
    out_wav = tmp_path / "wav.txt"
    out_other = tmp_path / "other.txt"
    assert cli.main([str(wav), "-o", str(out_wav)]) == 0
    assert cli.main([str(src), "-o", str(out_other)]) == 0
    assert out_other.read_text(encoding="utf-8") == out_wav.read_text(encoding="utf-8")
    assert list(tmp_root.iterdir()) == []


def test_mp3_with_segment_is_rejected(tmp_path, tmp_root, mocks, capsys):
    src = tmp_path / "song.mp3"
    src.write_bytes(b"ID3\x04" + b"\x00" * 64)
    assert cli.main([str(src), "-o", str(tmp_path / "o.txt"), "--start", "0"]) == cli.EXIT_USAGE
    assert "WAV" in capsys.readouterr().err


def test_notes_present_no_empty_warning(wav, tmp_root, mocks, capsys):
    assert cli.main([str(wav)]) == 0
    assert "ノートが1つも" not in capsys.readouterr().err


def test_size_limit_passed_to_bpm_and_stem_not_limited(wav, tmp_root, mocks):
    assert cli.main([str(wav), "--max-size-mb", "500"]) == 0
    assert mocks["detect_max_size"] == 500 * 1024 * 1024
    # 分離ステムは入力より大きくなりうるので、入力の上限に縛られない
    assert mocks["transcribe_max_size"] >= 500 * 1024 * 1024


def test_oversized_stem_is_not_rejected(wav, tmp_path, tmp_root, monkeypatch):
    """入力より大きいステムでも、実際の transcribe の検証でサイズ上限エラーにならない。"""
    from bass_tab import transcribe as tr

    def big_stem(wav_path, work_dir, max_size_bytes=0):
        out = Path(work_dir) / "bass.wav"
        with wave.open(str(out), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(44100)
            w.writeframes(b"\x00\x00\x00\x00" * 44100)
        return out

    monkeypatch.setattr(separate, "separate_bass", big_stem)
    monkeypatch.setattr(cli, "detect_tempo", lambda p, max_size_bytes=None: Tempo(100.0))
    monkeypatch.setattr(
        tr.importlib,
        "import_module",
        lambda name: type("M", (), {"predict": staticmethod(lambda p, **kw: (None, None, []))}),
    )
    # 入力(約1.6KB)より小さい上限では、ステム(約176KB)は上限超過になるはずだが通る
    args = [str(wav), "--max-size-mb", "0.002", "--engine", "basic-pitch", "-o", str(tmp_path / "o.txt")]
    assert cli.main(args) == 0


def test_engine_option_defaults_to_pyin_and_can_select_basic_pitch(wav, tmp_root, mocks):
    assert cli.main([str(wav)]) == 0
    assert mocks["engine"] == "pyin"
    assert cli.main([str(wav), "--engine", "basic-pitch"]) == 0
    assert mocks["engine"] == "basic-pitch"


def _fake_basic_pitch(monkeypatch, events):
    from bass_tab import transcribe as tr

    def stem(wav_path, work_dir, max_size_bytes=0):
        out = Path(work_dir) / "bass.wav"
        with wave.open(str(out), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(b"\x00\x00" * 800)
        return out

    monkeypatch.setattr(separate, "separate_bass", stem)
    monkeypatch.setattr(cli, "detect_tempo", lambda p, max_size_bytes=None: Tempo(100.0))
    monkeypatch.setattr(
        tr.importlib,
        "import_module",
        lambda name: type("M", (), {"predict": staticmethod(lambda p, **kw: (None, None, events))}),
    )


def _run_fold(wav, tmp_path, capsys, *extra):
    out = tmp_path / "o.txt"
    assert cli.main([str(wav), "--engine", "basic-pitch", "-o", str(out), "--force", *extra]) == 0
    return out.read_text(encoding="utf-8"), capsys.readouterr().err


LOW_EVENTS = [(0.0, 0.5, 22, 0.9, None), (1.0, 1.5, 40, 0.9, None)]


def test_fold_octave_rescues_out_of_range_note(wav, tmp_path, tmp_root, monkeypatch, capsys):
    _fake_basic_pitch(monkeypatch, LOW_EVENTS)
    folded_tab, err = _run_fold(wav, tmp_path, capsys, "--fold-octave")
    assert "オクターブ補正: 1 音" in err
    plain_tab, _ = _run_fold(wav, tmp_path, capsys)
    assert folded_tab != plain_tab  # 補正で救われた音の分だけ譜面が変わる


def test_quiet_suppresses_fold_and_noise_messages(wav, tmp_path, tmp_root, monkeypatch, capsys):
    _fake_basic_pitch(monkeypatch, LOW_EVENTS)
    _, err = _run_fold(wav, tmp_path, capsys, "--fold-octave", "--quiet")
    assert "オクターブ補正" not in err
    assert "ノイズ除去" not in err


def test_fold_and_noise_messages_shown_without_quiet(wav, tmp_path, tmp_root, monkeypatch, capsys):
    _fake_basic_pitch(monkeypatch, LOW_EVENTS)
    _, err = _run_fold(wav, tmp_path, capsys, "--fold-octave")
    assert "ノイズ除去" in err


def test_tuning_warning_shown_even_when_quiet(capsys):
    cli._make_notify(True)("警告: テスト", warning=True)
    cli._make_notify(True)("情報")
    assert capsys.readouterr().err == "警告: テスト\n"


def test_without_fold_octave_no_message(wav, tmp_path, tmp_root, monkeypatch, capsys):
    _fake_basic_pitch(monkeypatch, LOW_EVENTS)
    _, err = _run_fold(wav, tmp_path, capsys)
    assert "オクターブ補正" not in err


def test_fold_octave_silent_when_nothing_to_fix(wav, tmp_path, tmp_root, monkeypatch, capsys):
    _fake_basic_pitch(monkeypatch, [(0.0, 0.5, 40, 0.9, None)])
    _, err = _run_fold(wav, tmp_path, capsys, "--fold-octave")
    assert "オクターブ補正" not in err


def test_stdout_when_no_output(wav, tmp_root, mocks, capsys):
    assert cli.main([str(wav)]) == 0
    assert "|" in capsys.readouterr().out


def test_demucs_prints_do_not_pollute_tab_stdout(wav, tmp_root, mocks, monkeypatch, capsys):
    """実際の separate_bass 経由で Demucs が print しても、標準出力はTAB本文だけ。"""
    import sys
    import types

    def main(argv):
        print("Separated tracks will be stored in /tmp/x")
        out = Path(argv[argv.index("-o") + 1])
        d = out / "htdemucs" / Path(argv[-1]).stem
        d.mkdir(parents=True)
        (d / "bass.wav").write_bytes(b"x")

    mod = types.ModuleType("demucs.separate")
    mod.main = main
    monkeypatch.setitem(sys.modules, "demucs", types.ModuleType("demucs"))
    monkeypatch.setitem(sys.modules, "demucs.separate", mod)
    monkeypatch.setattr(separate, "separate_bass", real_separate_bass)
    assert cli.main([str(wav), "-q"]) == 0
    out = capsys.readouterr().out
    assert "Separated tracks" not in out
    assert out.startswith("# BPM:")


def test_manual_bpm_skips_detection(wav, tmp_path, tmp_root, mocks):
    assert cli.main([str(wav), "-o", str(tmp_path / "o.txt"), "--bpm", "90"]) == 0
    assert mocks["bpm"] == 0
    assert mocks["export_bpm"] == 90.0


@pytest.mark.parametrize("bad", ["0", "1000", "nan"])
def test_invalid_manual_bpm(wav, tmp_root, mocks, capsys, bad):
    with pytest.raises(SystemExit) as exc:
        cli.main([str(wav), "--bpm", bad])
    assert exc.value.code != 0
    assert "--bpm" in capsys.readouterr().err


def test_detected_offset_is_passed_to_export(wav, tmp_path, tmp_root, mocks):
    mocks["offset"] = 0.7
    assert cli.main([str(wav), "-o", str(tmp_path / "o.txt")]) == 0
    assert mocks["export_offset"] == 0.7


def test_manual_bpm_skips_detection(wav, tmp_path, tmp_root, mocks):
    assert cli.main([str(wav), "--bpm", "90", "-o", str(tmp_path / "o.txt")]) == 0
    assert mocks["bpm"] == 0
    assert mocks["export_bpm"] == 90.0
    assert mocks["export_offset"] == 0.0


def test_separation_failure(wav, tmp_root, mocks, monkeypatch, capsys):
    def boom(*a, **kw):
        raise separate.SeparationError("壊れた")

    monkeypatch.setattr(separate, "separate_bass", boom)
    assert cli.main([str(wav)]) == cli.EXIT_PROCESSING_FAILED
    assert "エラー" in capsys.readouterr().err
    assert list(tmp_root.iterdir()) == []


def test_transcription_failure(wav, tmp_root, mocks, monkeypatch, capsys):
    def boom(*a, **kw):
        raise cli.TranscriptionError("壊れた")

    monkeypatch.setattr(cli, "transcribe", boom)
    assert cli.main([str(wav)]) == cli.EXIT_PROCESSING_FAILED
    assert "エラー" in capsys.readouterr().err
    assert list(tmp_root.iterdir()) == []


def test_unexpected_exception_in_stage(wav, tmp_root, mocks, monkeypatch, capsys):
    def boom(*a, **kw):
        raise RuntimeError("x")

    monkeypatch.setattr(cli, "transcribe", boom)
    assert cli.main([str(wav)]) != 0
    assert "エラー" in capsys.readouterr().err
    assert list(tmp_root.iterdir()) == []


def test_detect_bpm_exception_is_reported(wav, tmp_root, mocks, monkeypatch, capsys):
    def boom(*a, **kw):
        raise RuntimeError("x")

    monkeypatch.setattr(cli, "detect_tempo", boom)
    assert cli.main([str(wav)]) != 0
    assert "エラー" in capsys.readouterr().err
    assert list(tmp_root.iterdir()) == []


@pytest.mark.parametrize("tempo_value, error", [(0.0, None), (None, RuntimeError("x"))])
def test_tempo_failure_warns_once_in_japanese(
    wav, tmp_path, tmp_root, mocks, monkeypatch, capsys, tempo_value, error
):
    """librosa が例外 / 範囲外BPMのとき、実際の detect_tempo の結果を CLI が「警告:」で1回出し120で続行する。"""
    import sys
    import types
    import warnings

    from bass_tab import tempo as tempo_mod

    def beat_track(y, sr):
        if error:
            raise error
        return tempo_value, []

    fake = types.SimpleNamespace(
        load=lambda p, sr=None, mono=True: ([0.0], 8000),
        beat=types.SimpleNamespace(beat_track=beat_track),
    )
    monkeypatch.setitem(sys.modules, "librosa", fake)
    monkeypatch.setattr(cli, "detect_tempo", tempo_mod.detect_tempo)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # PYTHONWARNINGS=ignore 相当
        assert cli.main([str(wav), "-o", str(tmp_path / "o.txt")]) == 0
    err = capsys.readouterr().err
    bpm_warnings = [l for l in err.splitlines() if l.startswith("警告:") and "BPM" in l]
    assert len(bpm_warnings) == 1
    assert "120" in bpm_warnings[0]
    assert "UserWarning" not in err
    assert mocks["export_bpm"] == tempo_mod.DEFAULT_BPM


# --- 合成音源を使った全体テスト ---

import shutil
import wave

from bass_tab.audio_input import validate_audio_path
from fixtures.synth import make_bass_wav

OPEN_STRING_NOTES = [28, 33, 38, 43]


def test_make_bass_wav_format(tmp_path):
    p = make_bass_wav(tmp_path / "a.wav", [28, 33, 38], bpm=60, sample_rate=8000)
    with wave.open(str(p)) as w:
        assert w.getframerate() == 8000
        assert w.getsampwidth() == 2
        assert w.getnchannels() == 1
        assert w.getnframes() == 3 * 8000  # 60BPM = 1拍1秒


def test_make_bass_wav_passes_validation(bass_wav):
    assert validate_audio_path(str(bass_wav)) == bass_wav.resolve()


def test_synthetic_wav_through_cli_with_mock_models(bass_wav, tmp_path, tmp_root, monkeypatch):
    def fake_separate(wav_path, work_dir, max_size_bytes=0):
        out = Path(work_dir) / "bass.wav"
        shutil.copy(wav_path, out)
        return out

    notes = [Note(start=i * 0.5, duration=0.5, midi=m) for i, m in enumerate(OPEN_STRING_NOTES)]
    monkeypatch.setattr(separate, "separate_bass", fake_separate)
    monkeypatch.setattr(cli, "transcribe", lambda p, **kw: notes)
    out = tmp_path / "out.txt"
    assert cli.main([str(bass_wav), "-o", str(out), "--bpm", "120"]) == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    # 各弦の開放弦（0フレット）が1つずつ並ぶ
    for name in ("G", "D", "A", "E"):
        rows = [l for l in lines if l.startswith(name + "|")]
        assert len(rows) == 1
        assert rows[0].count("0") == 1
    assert list(tmp_root.iterdir()) == []


from bass_tab.transcribe import RawNote


@pytest.fixture
def debug_mocks(monkeypatch):
    def fake_separate(wav_path, work_dir, max_size_bytes=0):
        out = Path(work_dir) / "bass.wav"
        out.write_bytes(b"stem")
        return out

    def fake_transcribe(p, max_size_bytes=None, raw_out=None, engine=None, **kw):
        if raw_out is not None:
            raw_out.append(RawNote(0.0, 0.5, 33, 0.8))
            raw_out.append(RawNote(0.0, 0.5, 90, 0.2))
        return [Note(start=0.0, duration=0.5, midi=33), Note(start=0.25, duration=0.5, midi=38)]

    monkeypatch.setattr(separate, "separate_bass", fake_separate)
    monkeypatch.setattr(cli, "transcribe", fake_transcribe)
    monkeypatch.setattr(cli, "detect_tempo", lambda p, max_size_bytes=None: Tempo(100.0, 0.25))


def test_debug_dir_saves_files(wav, tmp_path, tmp_root, debug_mocks):
    d = tmp_path / "dbg"
    assert cli.main([str(wav), "--debug-dir", str(d), "-o", str(tmp_path / "o.txt")]) == 0
    assert (d / "bass.wav").read_bytes() == b"stem"
    raw = (d / "notes_raw.csv").read_text(encoding="utf-8").splitlines()
    assert raw[0] == "start,end,midi,name,amplitude,confidence"
    assert len(raw) == 3 and "A1" in raw[1]
    assert len((d / "notes_clean.csv").read_text(encoding="utf-8").splitlines()) == 3
    summary = (d / "summary.txt").read_text(encoding="utf-8")
    assert "BPM: 100" in summary
    assert "生のノート数: 2" in summary
    assert "整理後のノート数: 2" in summary
    assert "同時に鳴っているノートの組の数: 1" in summary
    assert "割り当てできなかったノート数: 0" in summary
    assert list(tmp_root.iterdir()) == []


def test_debug_midi_failure_warns_and_still_outputs_tab(wav, tmp_path, tmp_root, debug_mocks, monkeypatch, capsys):
    import bass_tab.debug_output as debug_output

    def boom(path, notes):
        raise ValueError("bad midi")

    monkeypatch.setattr(debug_output, "write_midi", boom)
    d = tmp_path / "dbg"
    out = tmp_path / "o.txt"
    assert cli.main([str(wav), "--debug-dir", str(d), "-o", str(out)]) == 0
    assert out.read_text(encoding="utf-8").strip()
    assert "警告" in capsys.readouterr().err
    assert "notes.mid の保存に失敗" in (d / "summary.txt").read_text(encoding="utf-8")


def test_main_catches_unexpected_exception(monkeypatch, capsys):
    def boom(argv, stack):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(cli, "_run", boom)
    assert cli.main(["x.wav"]) == cli.EXIT_UNEXPECTED
    assert "エラー:" in capsys.readouterr().err


def test_main_keyboard_interrupt_still_130(monkeypatch):
    def boom(argv, stack):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_run", boom)
    assert cli.main(["x.wav"]) == cli.EXIT_INTERRUPTED


def test_no_debug_dir_saves_nothing(wav, tmp_path, tmp_root, debug_mocks):
    assert cli.main([str(wav), "-o", str(tmp_path / "o.txt")]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["o.txt", "song.wav", "tmproot"]


def test_debug_dir_refuses_overwrite_without_force(wav, tmp_path, tmp_root, debug_mocks):
    d = tmp_path / "dbg"
    d.mkdir()
    (d / "summary.txt").write_text("old")
    assert cli.main([str(wav), "--debug-dir", str(d)]) == cli.EXIT_OUTPUT_DEST
    assert (d / "summary.txt").read_text() == "old"
    assert cli.main([str(wav), "--debug-dir", str(d), "--force"]) == 0
    assert (d / "summary.txt").read_text(encoding="utf-8") != "old"


def test_debug_dir_must_not_be_a_file(wav, tmp_path, tmp_root, debug_mocks):
    f = tmp_path / "file"
    f.write_text("x")
    assert cli.main([str(wav), "--debug-dir", str(f)]) == cli.EXIT_OUTPUT_DEST


@pytest.mark.parametrize("name", ["summary.txt", "bass.wav", "notes_raw.csv", "notes_clean.csv", "notes.mid"])
@pytest.mark.parametrize("exists", [False, True])
def test_output_colliding_with_debug_file_is_rejected(wav, tmp_path, tmp_root, debug_mocks, capsys, name, exists):
    d = tmp_path / "dbg"
    if exists:
        d.mkdir()
    rc = cli.main([str(wav), "-o", str(d / name), "--debug-dir", str(d), "--force"])
    assert rc == cli.EXIT_OUTPUT_DEST
    if exists:  # dbg が無いときは、出力先の親が無い時点で別のメッセージで拒否される
        assert "デバッグ用ファイル" in capsys.readouterr().err
    assert not (d / name).exists()


def test_resolved_input_path_is_passed_downstream(wav, tmp_path, tmp_root, monkeypatch):
    link = tmp_path / "link.wav"
    link.symlink_to(wav)
    seen = {}

    def fake_separate(wav_path, work_dir, max_size_bytes=0):
        seen["separate"] = Path(wav_path)
        out = Path(work_dir) / "bass.wav"
        out.write_bytes(b"x")
        return out

    def fake_detect(p, max_size_bytes=None):
        seen["tempo"] = Path(p)
        return Tempo(100.0)

    monkeypatch.setattr(separate, "separate_bass", fake_separate)
    monkeypatch.setattr(cli, "transcribe", lambda p, **kw: [Note(start=0.0, duration=0.5, midi=33)])
    monkeypatch.setattr(cli, "detect_tempo", fake_detect)
    assert cli.main([str(link), "-o", str(tmp_path / "o.txt")]) == 0
    assert seen["separate"] == wav.resolve()
    assert seen["tempo"] == wav.resolve()


def test_debug_dir_swapped_to_symlink_before_write_fails(wav, tmp_path, tmp_root, debug_mocks, monkeypatch, capsys):
    d = tmp_path / "dbg"
    other = tmp_path / "other"
    other.mkdir()
    real_validate = cli.validate_debug_dir

    def validate_then_swap(*a, **kw):
        result = real_validate(*a, **kw)
        d.symlink_to(other, target_is_directory=True)  # 検証後に差し替えられた想定
        return result

    monkeypatch.setattr(cli, "validate_debug_dir", validate_then_swap)
    assert cli.main([str(wav), "--debug-dir", str(d)]) == cli.EXIT_OUTPUT_DEST
    assert "シンボリックリンク" in capsys.readouterr().err
    assert list(other.iterdir()) == []


def test_debug_file_symlink_fails_at_write_time(wav, tmp_path, tmp_root, debug_mocks, capsys):
    d = tmp_path / "dbg"
    d.mkdir()
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    (d / "summary.txt").symlink_to(victim)
    rc = cli.main([str(wav), "--debug-dir", str(d), "--force"])
    assert rc in (cli.EXIT_OUTPUT_DEST, cli.EXIT_INPUT_FILE)
    assert victim.read_text() == "keep"


def test_save_bass_wav_oserror_is_output_failed(wav, tmp_path, tmp_root, debug_mocks, monkeypatch, capsys):
    def boom(*a, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(cli, "save_bass_wav", boom)
    assert cli.main([str(wav), "--debug-dir", str(tmp_path / "dbg")]) == cli.EXIT_OUTPUT_DEST
    assert "デバッグ用ファイルを書き込めません" in capsys.readouterr().err


@pytest.mark.parametrize("target", ["file", "midi_file", "stdout"])
def test_write_debug_files_oserror_still_outputs_result(
    wav, tmp_path, tmp_root, debug_mocks, monkeypatch, capsys, target
):
    def boom(*a, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(cli, "write_debug_files", boom)
    argv = [str(wav), "--debug-dir", str(tmp_path / "dbg")]
    out = tmp_path / ("o.mid" if target == "midi_file" else "o.txt")
    if target != "stdout":
        argv += ["-o", str(out)]
    assert cli.main(argv) == cli.EXIT_OUTPUT_DEST
    captured = capsys.readouterr()
    if target == "stdout":
        assert "|" in captured.out
    elif target == "midi_file":
        assert out.read_bytes().startswith(b"MThd")
    else:
        assert "|" in out.read_text(encoding="utf-8")
    assert "エラー: デバッグ用ファイルを書き込めません" in captured.err
    assert "disk full" in captured.err


@pytest.mark.parametrize("with_debug", [False, True])
def test_transcribe_oserror_same_result_regardless_of_debug_dir(
    wav, tmp_path, tmp_root, debug_mocks, monkeypatch, capsys, with_debug
):
    def boom(*a, **kw):
        raise OSError("read failed")

    monkeypatch.setattr(cli, "transcribe", boom)
    argv = [str(wav)]
    if with_debug:
        argv += ["--debug-dir", str(tmp_path / "dbg")]
    assert cli.main(argv) == cli.EXIT_UNEXPECTED
    err = capsys.readouterr().err
    assert "予期しない問題" in err
    assert "デバッグ用ファイルを書き込めません" not in err


def test_output_with_other_name_in_debug_dir_is_allowed(wav, tmp_path, tmp_root, debug_mocks):
    d = tmp_path / "dbg"
    d.mkdir()
    assert cli.main([str(wav), "-o", str(d / "tab.txt"), "--debug-dir", str(d)]) == 0
    assert (d / "tab.txt").exists()
    assert (d / "summary.txt").exists()


@pytest.mark.slow
def test_synthetic_wav_through_cli_with_real_models(bass_wav, tmp_path, capsys):
    """実際の Demucs・Basic Pitch を使う。正弦波なので結果は緩く確認する。"""
    out = tmp_path / "real.txt"
    assert cli.main([str(bass_wav), "-o", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert any(c.isdigit() for c in text)


def test_notes_in_silent_region_are_dropped_and_logged(wav, tmp_path, tmp_root, debug_mocks, monkeypatch):
    # 0〜2秒はベースなし。0.0秒のノートは捨て、0.25秒のノートも捨てる（どちらも区間内）
    monkeypatch.setattr(cli, "measure_rms", lambda p: ([0.0] * 20 + [0.5] * 30, 0.1))
    d = tmp_path / "dbg"
    assert cli.main([str(wav), "--debug-dir", str(d), "-o", str(tmp_path / "o.txt")]) == 0
    summary = (d / "summary.txt").read_text(encoding="utf-8")
    assert "0.00 - 2.00" in summary
    assert "整理後のノート数: 0" in summary


def test_rms_failure_keeps_notes(wav, tmp_path, tmp_root, debug_mocks, monkeypatch, capsys):
    def boom(p):
        raise RuntimeError("x")

    monkeypatch.setattr(cli, "measure_rms", boom)
    d = tmp_path / "dbg"
    assert cli.main([str(wav), "--debug-dir", str(d), "-o", str(tmp_path / "o.txt")]) == 0
    assert "警告" in capsys.readouterr().err
    assert "整理後のノート数: 2" in (d / "summary.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "-inf", "abc", "1e305", "1e300", "1048577"])
def test_max_size_mb_invalid_value_exits_2(value, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["dummy.wav", "--max-size-mb", value])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "--max-size-mb" in err
    assert "Traceback" not in err


def _stub_gate(monkeypatch):
    """モックの bass.wav は本物のWAVではないので、音量ゲートの警告が出ないよう差し替える。"""
    monkeypatch.setattr(cli, "measure_rms", lambda _: ([], 0.01))
    monkeypatch.setattr(cli, "find_silent_regions", lambda *a, **kw: [])


def test_progress_goes_to_stderr_in_order(wav, tmp_root, mocks, capsys, monkeypatch):
    _stub_gate(monkeypatch)
    assert cli.main([str(wav)]) == 0
    out, err = capsys.readouterr()
    expected = [
        cli.PROGRESS_VALIDATE_START, cli.PROGRESS_VALIDATE_DONE,
        cli.PROGRESS_SEPARATE_START, cli.PROGRESS_SEPARATE_DONE,
        cli.PROGRESS_TRANSCRIBE_START, cli.PROGRESS_TRANSCRIBE_DONE,
        cli.PROGRESS_TEMPO_START, cli.PROGRESS_TEMPO_DONE,
        cli.PROGRESS_FINGERING_START, cli.PROGRESS_FINGERING_DONE,
        cli.PROGRESS_OUTPUT_START, cli.PROGRESS_OUTPUT_DONE,
    ]
    lines = err.splitlines()
    # 要約は進捗の後に、最後に1回だけ出る
    assert lines[: len(expected)] == expected
    assert lines[len(expected)] == "--- 処理結果の要約 ---"
    assert "/6]" not in out
    assert "|" in out


def test_quiet_suppresses_progress(wav, tmp_root, mocks, capsys, monkeypatch):
    _stub_gate(monkeypatch)
    assert cli.main([str(wav), "-q"]) == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert "|" in out


def test_progress_precedes_error_on_failed_stage(wav, tmp_root, mocks, monkeypatch, capsys):
    def boom(*a, **kw):
        raise cli.TranscriptionError("失敗")

    monkeypatch.setattr(cli, "transcribe", boom)
    assert cli.main([str(wav)]) == cli.EXIT_PROCESSING_FAILED
    lines = capsys.readouterr().err.splitlines()
    assert lines[-2] == cli.PROGRESS_TRANSCRIBE_START
    assert lines[-1].startswith("エラー: 音程検出に失敗しました")


@pytest.mark.parametrize(
    "text,expected",
    [("4/4", (4, 4)), ("3/4", (3, 4)), ("6/8", (6, 8)), (" 7/16 ", (7, 16)), ("2/2", (2, 2))],
)
def test_parse_time_signature_valid(text, expected):
    assert cli.parse_time_signature(text) == expected


@pytest.mark.parametrize("text", ["abc", "0/4", "4/3", "4/", "/4", "", "4", "-3/4", "3/4/4", "100/4", "4/0"])
def test_parse_time_signature_invalid(text):
    with pytest.raises(ValueError):
        cli.parse_time_signature(text)


def _bar_widths(tab: str) -> list[int]:
    line = next(ln for ln in tab.splitlines() if "|" in ln)
    return [len(seg) for seg in line.split("|")[1:-1]]


@pytest.mark.parametrize("sig", ["3/4", "6/8"])
def test_time_signature_gives_12_column_bars(wav, tmp_root, mocks, capsys, sig):
    assert cli.main([str(wav), "--time-signature", sig, "-q"]) == 0
    widths = _bar_widths(capsys.readouterr().out)
    # モックの音は1桁フレットなので、1列 = 2文字（数字＋余白）。1小節 = 12列 = 24文字
    assert widths == [12 * 2]


def test_default_time_signature_same_as_4_4(wav, tmp_root, mocks, capsys):
    assert cli.main([str(wav), "-q"]) == 0
    default = capsys.readouterr().out
    assert cli.main([str(wav), "--time-signature", "4/4", "-q"]) == 0
    assert capsys.readouterr().out == default


@pytest.mark.parametrize("value", ["abc", "0/4", "4/3", "4/"])
def test_invalid_time_signature_exits_2(wav, tmp_root, mocks, capsys, value):
    assert cli.main([str(wav), "--time-signature", value]) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "--time-signature" in err
    assert "Traceback" not in err


def test_header_marks_auto_detected_bpm(wav, tmp_root, mocks, capsys):
    assert cli.main([str(wav), "-q"]) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith("# BPM: 100 /") and "自動検出" in first


def test_header_no_auto_note_with_manual_bpm_and_five_strings(wav, tmp_root, mocks, capsys, monkeypatch):
    monkeypatch.setattr(cli, "transcribe", lambda p, **kw: [Note(start=0.0, duration=0.5, midi=33)])
    assert cli.main([str(wav), "-q", "--bpm", "90", "--strings", "5"]) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith("# BPM: 90（指定） /") and "自動検出" not in first
    assert "調弦: B0 E1 A1 D2 G2" in first


@pytest.mark.parametrize("bad", ["0", "-5", "abc", "1000", "nan", "inf"])
def test_bpm_rejected_at_argparse_with_japanese_message(wav, tmp_root, mocks, capsys, bad):
    with pytest.raises(SystemExit) as exc:
        cli.main([str(wav), "--bpm", bad])
    assert exc.value.code == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "--bpm" in err and ("指定してください" in err)
    assert mocks["bpm"] == 0


def test_manual_bpm_marked_in_header_summary_and_midi(wav, tmp_path, tmp_root, mocks, capsys):
    assert cli.main([str(wav), "--bpm", "100"]) == 0
    captured = capsys.readouterr()
    assert captured.out.splitlines()[0].startswith("# BPM: 100（指定） /")
    assert "手動指定" in captured.err
    assert mocks["bpm"] == 0
    mid = tmp_path / "o.mid"
    assert cli.main([str(wav), "--bpm", "100", "-o", str(mid), "-q"]) == 0
    assert mocks["bpm"] == 0 and mocks["export_bpm"] == 100.0
    assert mid.read_bytes().startswith(b"MThd")


def test_manual_bpm_with_start_end_grid_and_time_signature(wav, tmp_path, tmp_root, mocks, capsys):
    argv = [str(wav), "--bpm", "90", "--start", "0", "--end", "0.05", "--grid", "12", "--time-signature", "6/8", "-q"]
    assert cli.main(argv) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith("# BPM: 90（指定） /") and "拍子: 6/8" in first
    assert mocks["bpm"] == 0 and mocks["export_bpm"] == 90.0


# --- 処理結果の要約（標準エラー） ---
from bass_tab.debug_output import SUMMARY_TITLE, format_summary


def test_summary_printed_on_stderr_not_stdout(wav, tmp_root, mocks, capsys):
    assert cli.main([str(wav)]) == 0
    captured = capsys.readouterr()
    assert SUMMARY_TITLE in captured.err
    assert "ノート数: 1" in captured.err
    assert "BPM: 100（自動検出）" in captured.err
    assert "A1〜A1" in captured.err
    assert "割り当てできなかったノート数: 0" in captured.err
    assert SUMMARY_TITLE not in captured.out


def test_summary_shows_manual_bpm(wav, tmp_root, mocks, capsys):
    assert cli.main([str(wav), "--bpm", "90"]) == 0
    assert "BPM: 90（手動指定）" in capsys.readouterr().err


def test_quiet_has_no_summary(wav, tmp_root, mocks, capsys):
    assert cli.main([str(wav), "--quiet"]) == 0
    assert SUMMARY_TITLE not in capsys.readouterr().err


def test_summary_does_not_change_tab_output(wav, tmp_path, tmp_root, mocks, capsys):
    normal, quiet = tmp_path / "a.txt", tmp_path / "b.txt"
    assert cli.main([str(wav), "-o", str(normal)]) == 0
    assert cli.main([str(wav), "-o", str(quiet), "--quiet"]) == 0
    assert normal.read_text(encoding="utf-8") == quiet.read_text(encoding="utf-8")


def test_format_summary_handles_empty_input():
    text = format_summary(note_count=0, unplayable_count=0, bpm=120.0, bpm_auto=False)
    assert isinstance(text, str)
    assert "ノート数: 0" in text


class _FailingStdout:
    def __init__(self, exc):
        self.exc = exc

    def write(self, s):
        raise self.exc

    def flush(self):
        pass


def test_stdout_closed_pipe_exits_5_without_traceback(wav, tmp_root, mocks, monkeypatch, capsys):
    monkeypatch.setattr(cli.sys, "stdout", _FailingStdout(BrokenPipeError()))
    assert cli.main([str(wav), "--quiet"]) == cli.EXIT_OUTPUT_DEST == 4
    assert "Traceback" not in capsys.readouterr().err


def test_stdout_unencodable_exits_5_with_japanese_message(wav, tmp_root, mocks, monkeypatch, capsys):
    exc = UnicodeEncodeError("ascii", "あ", 0, 1, "ordinal not in range")
    monkeypatch.setattr(cli.sys, "stdout", _FailingStdout(exc))
    assert cli.main([str(wav), "--quiet"]) == 4
    assert "文字コード" in capsys.readouterr().err


def _forbid_separation(monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("separate must not be called")

    monkeypatch.setattr(separate, "separate_bass", boom)
    monkeypatch.setattr(cli, "separated_bass", boom)


def test_no_separate_skips_separation_and_transcribes_input(wav, tmp_path, tmp_root, monkeypatch):
    seen = {}

    def fake_transcribe(p, max_size_bytes=None, engine=None, **kw):
        seen["path"] = p
        return [Note(start=0.0, duration=0.5, midi=33)]

    _forbid_separation(monkeypatch)
    monkeypatch.setattr(cli, "transcribe", fake_transcribe)
    monkeypatch.setattr(cli, "detect_tempo", lambda p, max_size_bytes=None: Tempo(100.0, 0.0))
    out = tmp_path / "out.txt"
    assert cli.main([str(wav), "--no-separate", "-o", str(out)]) == 0
    assert Path(seen["path"]).resolve() == wav.resolve()
    assert "|" in out.read_text(encoding="utf-8")
    assert wav.exists()


def test_no_separate_with_start_end(wav, tmp_path, tmp_root, mocks, monkeypatch):
    _forbid_separation(monkeypatch)
    seen = {}

    def fake_transcribe(p, **kw):
        seen["path"] = p
        return [Note(start=0.0, duration=0.5, midi=33)]

    monkeypatch.setattr(cli, "transcribe", fake_transcribe)
    assert cli.main([str(wav), "--no-separate", "--start", "0", "--end", "0.05", "-o", str(tmp_path / "o.txt")]) == 0
    assert Path(seen["path"]).resolve() != wav.resolve()  # 切り出した一時WAV
    assert list(tmp_root.iterdir()) == []


def test_no_separate_with_debug_dir_collision_still_rejected(wav, tmp_path, tmp_root, debug_mocks):
    d = tmp_path / "dbg"
    d.mkdir()
    rc = cli.main([str(wav), "--no-separate", "-o", str(d / "bass.wav"), "--debug-dir", str(d), "--force"])
    assert rc == cli.EXIT_OUTPUT_DEST
    assert not (d / "bass.wav").exists()


def test_no_separate_with_debug_dir_saves_input_as_bass_wav(wav, tmp_path, tmp_root, debug_mocks):
    d = tmp_path / "dbg"
    assert cli.main([str(wav), "--no-separate", "--debug-dir", str(d), "-o", str(tmp_path / "o.txt")]) == 0
    assert (d / "bass.wav").read_bytes() == wav.read_bytes()


def test_no_separate_invalid_inputs_exit_nonzero(wav, tmp_path, tmp_root, mocks, capsys):
    assert cli.main([str(tmp_path / "none.wav"), "--no-separate"]) == cli.EXIT_INPUT_FILE
    assert "エラー: 入力ファイルが見つかりません" in capsys.readouterr().err
    assert cli.main([str(wav), "--no-separate", "--max-size-mb", "0.0001"]) == cli.EXIT_INPUT_FILE
    assert "エラー" in capsys.readouterr().err


def _irregular_tempo(monkeypatch):
    beats = tuple(i * 0.5 + (0.15 if i % 2 else 0) for i in range(16))
    monkeypatch.setattr(cli, "detect_tempo", lambda p, max_size_bytes=None: Tempo(120.0, beats[0], beats))


def test_cli_tempo_warning_on_stderr_only(wav, tmp_root, mocks, monkeypatch, capsys):
    _irregular_tempo(monkeypatch)
    assert cli.main([str(wav)]) == 0
    cap = capsys.readouterr()
    assert "--bpm" in cap.err and "テンポが一定でない" in cap.err
    assert "テンポが一定でない" not in cap.out


def test_cli_tempo_warning_suppressed_by_quiet_and_bpm(wav, tmp_root, mocks, monkeypatch, capsys):
    _irregular_tempo(monkeypatch)
    assert cli.main([str(wav), "--quiet"]) == 0
    assert "テンポが一定でない" not in capsys.readouterr().err
    assert cli.main([str(wav), "--bpm", "120"]) == 0
    assert "テンポが一定でない" not in capsys.readouterr().err


def test_normal_volume_has_no_volume_warning(wav, tmp_root, mocks, capsys):
    assert cli.main([str(wav)]) == 0
    assert audio_input.WARNING_LOW_VOLUME not in capsys.readouterr().err


@pytest.mark.parametrize("amplitude", [0.002, 0.0])
@pytest.mark.parametrize("extra", [[], ["--quiet"]])
def test_low_volume_warns_even_when_quiet(tmp_path, tmp_root, mocks, capsys, amplitude, extra):
    src = _write_sine_wav(tmp_path / "quiet.wav", amplitude)
    assert cli.main([str(src), "-o", str(tmp_path / "o.txt"), *extra]) == 0
    assert audio_input.WARNING_LOW_VOLUME in capsys.readouterr().err


def test_silent_wav_keeps_no_notes_warning(tmp_path, tmp_root, mocks, monkeypatch, capsys):
    monkeypatch.setattr(cli, "transcribe", lambda p, max_size_bytes=None, engine=None, **kw: [])
    src = _write_sine_wav(tmp_path / "silent.wav", 0.0)
    assert cli.main([str(src), "-o", str(tmp_path / "o.txt"), "--quiet"]) == 0
    err = capsys.readouterr().err
    assert audio_input.WARNING_LOW_VOLUME in err
    assert cli.WARNING_NO_NOTES in err


def test_low_volume_warning_levels(tmp_path):
    assert audio_input.low_volume_warning(_write_sine_wav(tmp_path / "a.wav", 0.5)) is None
    assert audio_input.low_volume_warning(_write_sine_wav(tmp_path / "b.wav", 0.002)) == audio_input.WARNING_LOW_VOLUME
    flac = tmp_path / "c.flac"
    flac.write_bytes(b"fLaC" + b"\x00" * 64)
    assert audio_input.low_volume_warning(flac) is None  # WAV以外は測らない


def _write_long_wav(path, width, amplitude, frames):
    """長い疑似WAV（width=2/3 は PCM、4 は 32bit PCM）。値は一定の矩形波で、読む量の検証用。"""
    top = (1 << (8 * width - 1)) - 1
    v = int(amplitude * top)
    pattern = v.to_bytes(width, "little", signed=True) + (-v).to_bytes(width, "little", signed=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(width)
        w.setframerate(44100)
        w.writeframes(pattern * frames)
    return path


@pytest.mark.parametrize("width", [2, 3, 4])
def test_measure_wav_levels_long_file_reads_bounded_samples(tmp_path, width, monkeypatch):
    frames = 44100 * 60  # 1分（窓の合計より十分長い）
    path = _write_long_wav(tmp_path / "long.wav", width, 0.5, frames)
    read_samples = []
    real = audio_input._iter_float_samples

    def counting(p):
        for chunk in real(p):
            read_samples.append(len(chunk))
            yield chunk

    monkeypatch.setattr(audio_input, "_iter_float_samples", counting)
    rms, peak = audio_input.measure_wav_levels(path)
    assert rms == pytest.approx(0.5, abs=0.01)
    assert peak == pytest.approx(0.5, abs=0.01)
    limit = audio_input.LEVEL_WINDOW_COUNT * audio_input.LEVEL_WINDOW_FRAMES * 2  # ステレオ
    assert sum(read_samples) <= limit
    assert sum(read_samples) < frames * 2 / 4  # 全サンプルは走査しない
    assert audio_input.low_volume_warning(path) is None


def test_measure_wav_levels_long_silent_file_warns(tmp_path):
    path = _write_long_wav(tmp_path / "silent.wav", 2, 0.0, 44100 * 60)
    assert audio_input.low_volume_warning(path) == audio_input.WARNING_LOW_VOLUME


def test_level_windows_short_file_is_fully_read():
    assert audio_input._level_windows(1000) == [(0, 1000)]
    windows = audio_input._level_windows(10_000_000)
    assert len(windows) == audio_input.LEVEL_WINDOW_COUNT
    assert windows[0][0] == 0
    assert windows[-1][0] + windows[-1][1] == 10_000_000
