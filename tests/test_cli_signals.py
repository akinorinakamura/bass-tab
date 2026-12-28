"""SIGTERM / SIGHUP で中断しても、一時ディレクトリが残らないことのテスト。

分離（Demucs）はモックに置き換え、処理の途中で自分自身にシグナルを送る。
"""
import os
import signal
import sys
import tempfile
import types
import wave
from pathlib import Path

import pytest

from bass_tab import cli, separate
from bass_tab.models import Note
from bass_tab.tempo import Tempo

pytestmark = pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="SIGHUP がない環境")

SIGNAL_NAMES = ("SIGTERM", "SIGHUP")


@pytest.fixture(autouse=True)
def outer_handlers():
    """テスト前のハンドラを差し替える。CLI が登録し損ねても pytest が終了しないようにする。"""
    calls = []

    def outer(signum, frame):
        calls.append(signum)

    saved = {name: signal.signal(getattr(signal, name), outer) for name in SIGNAL_NAMES}
    yield types.SimpleNamespace(handler=outer, calls=calls)
    for name, handler in saved.items():
        signal.signal(getattr(signal, name), handler)


@pytest.fixture
def temp_root(tmp_path, monkeypatch):
    root = tmp_path / "tmp"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "two.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 8000 * 2)
    return p


def _mock_pipeline(monkeypatch, temp_root, signum, seen):
    """Demucs が出力を書いた直後にシグナルを受ける状況を作る。"""

    def fake_demucs(args):
        out = Path(args[args.index("-o") + 1]) / separate.MODEL_NAME / Path(args[-1]).stem
        out.mkdir(parents=True)
        (out / "bass.wav").write_bytes(Path(args[-1]).read_bytes())
        seen.extend(p.name for p in temp_root.iterdir())
        os.kill(os.getpid(), signum)

    monkeypatch.setitem(sys.modules, "demucs.separate", types.SimpleNamespace(main=fake_demucs))
    monkeypatch.setattr(cli, "detect_tempo", lambda p, max_size_bytes=None: Tempo(100.0, 0.0))
    monkeypatch.setattr(
        cli, "transcribe", lambda p, max_size_bytes=None, engine=None, **kw: [Note(start=0.0, duration=0.5, midi=33)]
    )


@pytest.mark.parametrize("name", SIGNAL_NAMES)
def test_signal_removes_temp_dirs(monkeypatch, capsys, temp_root, wav, outer_handlers, name):
    signum = getattr(signal, name)
    seen = []
    _mock_pipeline(monkeypatch, temp_root, signum, seen)

    code = cli.main([str(wav), "--start", "0", "--end", "1"])

    err = capsys.readouterr().err
    assert code == 128 + signum
    assert cli.MESSAGE_INTERRUPTED in err
    assert "Traceback" not in err
    # 切り出しと分離の両方の一時ディレクトリがある状態で中断し、どちらも残らない
    assert any(n.startswith("bass_tab_seg_") for n in seen)
    assert any(n.startswith("bass_tab_") and not n.startswith("bass_tab_seg_") for n in seen)
    assert list(temp_root.iterdir()) == []
    assert signal.getsignal(signum) is outer_handlers.handler
    assert outer_handlers.calls == []


def test_second_signal_does_not_interrupt_cleanup(monkeypatch, temp_root, wav):
    _mock_pipeline(monkeypatch, temp_root, signal.SIGTERM, [])
    real_rmtree = separate.shutil.rmtree

    def rmtree_with_signal(*args, **kwargs):
        os.kill(os.getpid(), signal.SIGTERM)
        real_rmtree(*args, **kwargs)

    monkeypatch.setattr(separate.shutil, "rmtree", rmtree_with_signal)

    assert cli.main([str(wav), "--start", "0", "--end", "1"]) == 128 + signal.SIGTERM
    assert list(temp_root.iterdir()) == []


def test_ignored_sighup_keeps_processing(monkeypatch, capsys, temp_root, wav):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)  # nohup 相当
    _mock_pipeline(monkeypatch, temp_root, signal.SIGHUP, [])

    code = cli.main([str(wav)])

    assert code == 0
    assert cli.MESSAGE_INTERRUPTED not in capsys.readouterr().err
    assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    assert list(temp_root.iterdir()) == []


def test_handlers_restored_after_normal_run(monkeypatch, temp_root, wav, outer_handlers):
    _mock_pipeline(monkeypatch, temp_root, 0, [])  # シグナル 0 は何も送らない

    assert cli.main([str(wav)]) == 0
    for name in SIGNAL_NAMES:
        assert signal.getsignal(getattr(signal, name)) is outer_handlers.handler
