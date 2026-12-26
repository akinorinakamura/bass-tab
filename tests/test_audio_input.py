import os
import struct
import wave

import pytest

from bass_tab.audio_input import (
    InputValidationError,
    validate_audio_path,
    validate_output_path,
    write_output_atomic,
)
from bass_tab.cli import main


def make_wav(path, frames=100):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * frames)
    return path


def make_raw_wav(path, code, bits, extensible=False, frames=100):
    """fmt の形式コードを指定して WAV を手組みする（float / extensible 用）。"""
    ch, rate = 1, 8000
    block = ch * bits // 8
    fmt = struct.pack("<HHIIHH", 0xFFFE if extensible else code, ch, rate, rate * block, block, bits)
    if extensible:
        guid = struct.pack("<H", code) + b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
        fmt += struct.pack("<HHI", 22, bits, 4) + guid
    data = b"\x00" * (block * frames)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


def test_float_wav_accepted(tmp_path):
    p = make_raw_wav(tmp_path / "f.wav", 3, 32)
    assert validate_audio_path(p) == p.resolve()


def test_extensible_wav_accepted(tmp_path):
    p = make_raw_wav(tmp_path / "e.wav", 1, 24, extensible=True)
    assert validate_audio_path(p) == p.resolve()


def test_unknown_format_code_rejected(tmp_path):
    p = make_raw_wav(tmp_path / "x.wav", 0x55, 16)
    with pytest.raises(InputValidationError, match="WAV"):
        validate_audio_path(p)


def test_riff_without_fmt_rejected(tmp_path):
    p = tmp_path / "n.wav"
    p.write_bytes(b"RIFF\x04\x00\x00\x00WAVE")
    with pytest.raises(InputValidationError, match="WAV"):
        validate_audio_path(p)


def test_valid_wav_accepted(tmp_path):
    p = make_wav(tmp_path / "a.wav")
    assert validate_audio_path(p) == p.resolve()


def test_missing_file_rejected(tmp_path):
    with pytest.raises(InputValidationError, match="見つかりません"):
        validate_audio_path(tmp_path / "none.wav")


def test_wrong_extension_rejected(tmp_path):
    p = tmp_path / "a.m4a"
    p.write_bytes(b"x")
    with pytest.raises(InputValidationError, match="拡張子"):
        validate_audio_path(p)


@pytest.mark.parametrize("name,magic", [("a.flac", b"fLaC"), ("a.ogg", b"OggS"), ("A.FLAC", b"fLaC")])
def test_flac_ogg_accepted_with_magic(tmp_path, name, magic):
    p = tmp_path / name
    p.write_bytes(magic + b"\x00" * 32)
    assert validate_audio_path(p) == p.resolve()


@pytest.mark.parametrize("name", ["a.flac", "a.ogg"])
def test_flac_ogg_wrong_magic_rejected(tmp_path, name):
    p = tmp_path / name
    p.write_bytes(b"RIFF....WAVEfmt " + b"\x00" * 32)
    with pytest.raises(InputValidationError, match=name.split(".")[1].upper()):
        validate_audio_path(p)


def test_flac_magic_in_ogg_rejected(tmp_path):
    p = tmp_path / "a.ogg"
    p.write_bytes(b"fLaC" + b"\x00" * 32)
    with pytest.raises(InputValidationError, match="OGG"):
        validate_audio_path(p)


def test_unsupported_extension_message_lists_formats(tmp_path):
    p = tmp_path / "a.m4a"
    p.write_bytes(b"ID3")
    with pytest.raises(InputValidationError) as ei:
        validate_audio_path(p)
    for ext in (".wav", ".flac", ".ogg", ".mp3"):
        assert ext in str(ei.value)


def test_flac_size_limit_symlink_and_parent_ref(tmp_path):
    p = tmp_path / "a.flac"
    p.write_bytes(b"fLaC" + b"\x00" * 1000)
    with pytest.raises(InputValidationError, match="サイズ"):
        validate_audio_path(p, max_size_bytes=100)
    link = tmp_path / "link.flac"
    link.symlink_to(p)
    assert validate_audio_path(link) == p.resolve()
    other = tmp_path / "secret.txt"
    other.write_bytes(b"fLaC")
    bad = tmp_path / "bad.flac"
    bad.symlink_to(other)
    with pytest.raises(InputValidationError, match="拡張子"):
        validate_audio_path(bad)
    (tmp_path / "sub").mkdir()
    with pytest.raises(InputValidationError, match=r"\.\."):
        validate_audio_path(tmp_path / "sub" / ".." / "a.flac")


def test_fake_wav_rejected(tmp_path):
    p = tmp_path / "fake.wav"
    p.write_bytes(b"this is not a wav file")
    with pytest.raises(InputValidationError, match="WAV"):
        validate_audio_path(p)


def test_size_limit(tmp_path):
    p = make_wav(tmp_path / "a.wav", frames=1000)
    with pytest.raises(InputValidationError, match="サイズ"):
        validate_audio_path(p, max_size_bytes=100)
    assert validate_audio_path(p, max_size_bytes=10**6)


def test_directory_rejected(tmp_path):
    d = tmp_path / "dir.wav"
    d.mkdir()
    with pytest.raises(InputValidationError, match="通常のファイル"):
        validate_audio_path(d)


def test_parent_reference_rejected(tmp_path):
    make_wav(tmp_path / "a.wav")
    (tmp_path / "sub").mkdir()
    with pytest.raises(InputValidationError, match=r"\.\."):
        validate_audio_path(tmp_path / "sub" / ".." / "a.wav")


def test_symlink_policy_validates_resolved_target(tmp_path):
    real = make_wav(tmp_path / "real.wav")
    link = tmp_path / "link.wav"
    link.symlink_to(real)
    assert validate_audio_path(link) == real.resolve()
    # .wav 名のリンクでも、リンク先が WAV でなければ拒否する
    other = tmp_path / "secret.txt"
    other.write_bytes(b"secret")
    bad = tmp_path / "bad.wav"
    bad.symlink_to(other)
    with pytest.raises(InputValidationError, match="拡張子"):
        validate_audio_path(bad)


def test_output_parent_must_exist(tmp_path):
    with pytest.raises(InputValidationError, match="親ディレクトリ"):
        validate_output_path(tmp_path / "nodir" / "out.txt")


def test_output_directory_rejected(tmp_path):
    with pytest.raises(InputValidationError, match="ディレクトリ"):
        validate_output_path(tmp_path)


def test_output_parent_reference_rejected(tmp_path):
    with pytest.raises(InputValidationError, match=r"\.\."):
        validate_output_path(tmp_path / ".." / "out.txt")


def test_output_ok(tmp_path):
    assert validate_output_path(tmp_path / "out.txt") == tmp_path.resolve() / "out.txt"


def test_output_same_as_input_rejected(tmp_path):
    wav = make_wav(tmp_path / "a.wav")
    with pytest.raises(InputValidationError, match="入力ファイルと同じ"):
        validate_output_path(wav, input_path=wav, force=True)


def test_output_existing_rejected_without_force(tmp_path):
    out = tmp_path / "out.txt"
    out.write_text("old")
    with pytest.raises(InputValidationError, match="--force"):
        validate_output_path(out)
    assert validate_output_path(out, force=True) == out.resolve()


def test_output_symlink_rejected(tmp_path):
    real = tmp_path / "real.txt"
    real.write_text("x")
    link = tmp_path / "link.txt"
    link.symlink_to(real)
    with pytest.raises(InputValidationError, match="シンボリックリンク"):
        validate_output_path(link, force=True)


def test_cli_output_same_as_input_exit_2(tmp_path, capsys):
    wav = make_wav(tmp_path / "a.wav")
    before = wav.read_bytes()
    assert main([str(wav), "-o", str(wav)]) == 4
    assert wav.read_bytes() == before
    assert "エラー" in capsys.readouterr().err


def test_cli_output_existing_exit_2(tmp_path):
    wav = make_wav(tmp_path / "a.wav")
    out = tmp_path / "out.txt"
    out.write_text("old")
    assert main([str(wav), "-o", str(out)]) == 4
    assert out.read_text() == "old"


def test_cli_output_symlink_exit_2(tmp_path):
    wav = make_wav(tmp_path / "a.wav")
    real = tmp_path / "real.txt"
    real.write_text("old")
    link = tmp_path / "link.txt"
    link.symlink_to(real)
    assert main([str(wav), "-o", str(link), "--force"]) == 4
    assert real.read_text() == "old"


def test_cli_missing_input_exit_2(tmp_path, capsys):
    assert main([str(tmp_path / "none.wav")]) == 3
    assert "エラー" in capsys.readouterr().err


def test_cli_fake_wav_exit_2(tmp_path, capsys):
    p = tmp_path / "fake.wav"
    p.write_bytes(b"xxxx")
    assert main([str(p)]) == 3
    assert "WAV" in capsys.readouterr().err


def test_cli_bad_output_exit_2(tmp_path, capsys):
    p = make_wav(tmp_path / "a.wav")
    assert main([str(p), "--output", str(tmp_path / "nodir" / "o.txt")]) == 4
    assert "親ディレクトリ" in capsys.readouterr().err


def test_cli_size_limit_option(tmp_path, capsys):
    p = make_wav(tmp_path / "a.wav", frames=10000)
    assert main([str(p), "--max-size-mb", "0.001"]) == 3


def test_cli_valid_input_passes_validation(tmp_path, capsys):
    p = make_wav(tmp_path / "a.wav")
    # 検証は通り、次の段階（音源分離）に進む（CIにはDemucsが無いので分離で失敗する）
    assert main([str(p), "--output", str(tmp_path / "o.txt")]) != 2
    assert "未実装" not in capsys.readouterr().err


def test_atomic_write_creates_and_overwrites(tmp_path):
    out = tmp_path / "o.txt"
    write_output_atomic(out, "a", force=False)
    assert out.read_text(encoding="utf-8") == "a"
    write_output_atomic(out, "b", force=True)
    assert out.read_text(encoding="utf-8") == "b"
    assert [p.name for p in tmp_path.iterdir()] == ["o.txt"]


def test_atomic_write_rejects_symlink_swapped_in(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    out = tmp_path / "o.txt"
    out.symlink_to(victim)
    with pytest.raises(InputValidationError):
        write_output_atomic(out, "evil", force=True)
    assert victim.read_text() == "keep"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["o.txt", "victim.txt"]


def test_atomic_write_failure_keeps_existing_and_cleans_tmp(tmp_path, monkeypatch):
    out = tmp_path / "o.txt"
    out.write_text("old")

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        write_output_atomic(out, "new", force=True)
    assert out.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["o.txt"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX のみ")
def test_write_output_atomic_new_file_follows_umask(tmp_path):
    old = os.umask(0o022)
    try:
        out = tmp_path / "new.txt"
        write_output_atomic(out, "a")
    finally:
        os.umask(old)
    assert (out.stat().st_mode & 0o777) == 0o644


@pytest.mark.skipif(os.name != "posix", reason="POSIX のみ")
def test_write_output_atomic_force_keeps_existing_mode(tmp_path):
    out = tmp_path / "old.txt"
    out.write_text("x")
    os.chmod(out, 0o664)
    write_output_atomic(out, "y", force=True)
    assert out.read_text() == "y"
    assert (out.stat().st_mode & 0o777) == 0o664


def _riff(chunks: bytes) -> bytes:
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


def _fmt_chunk() -> bytes:
    fmt = struct.pack("<HHIIHH", 1, 1, 8000, 16000, 2, 16)
    return b"fmt " + struct.pack("<I", len(fmt)) + fmt


def test_wav_with_large_chunk_before_fmt_accepted(tmp_path):
    big = b"\x00" * (200 * 1024)
    data = b"data" + struct.pack("<I", 2) + b"\x00\x00"
    p = tmp_path / "big.wav"
    p.write_bytes(_riff(b"LIST" + struct.pack("<I", len(big)) + big + _fmt_chunk() + data))
    assert validate_audio_path(p) == p.resolve()


def test_wav_without_fmt_rejected(tmp_path):
    p = tmp_path / "nofmt.wav"
    p.write_bytes(_riff(b"data" + struct.pack("<I", 2) + b"\x00\x00"))
    with pytest.raises(InputValidationError):
        validate_audio_path(p)


def test_wav_chunk_size_beyond_file_rejected(tmp_path):
    p = tmp_path / "huge.wav"
    p.write_bytes(_riff(b"LIST" + struct.pack("<I", 0xFFFFFFF0) + b"\x00" * 16 + _fmt_chunk()))
    with pytest.raises(InputValidationError):
        validate_audio_path(p)


def test_wav_many_chunks_scan_is_bounded(tmp_path):
    junk = (b"JUNK" + struct.pack("<I", 0)) * 5000
    p = tmp_path / "many.wav"
    p.write_bytes(_riff(junk + _fmt_chunk()))
    with pytest.raises(InputValidationError):
        validate_audio_path(p)
