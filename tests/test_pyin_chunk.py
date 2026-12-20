"""pYIN のチャンク分割のテスト。結合ロジックはモックで、境界の挙動は実 librosa で確かめる。"""
import types

import numpy as np
import pytest

from bass_tab import pyin_pitch
from bass_tab.pyin_pitch import HOP_LENGTH, _pyin_chunked

SR = 22050


def _fake_librosa(calls):
    """フレーム j の f0 を「そのフレーム中心のサンプル値」にする。位置がずれれば値でわかる。"""

    def pyin(y, **kw):
        calls.append(len(y))
        n = 1 + len(y) // HOP_LENGTH  # center=True 相当のフレーム数
        f0 = np.asarray(y)[np.minimum(np.arange(n) * HOP_LENGTH, len(y) - 1)].astype(float)
        return f0, np.ones(n, dtype=bool), f0 / 1000.0

    return types.SimpleNamespace(pyin=pyin)


def test_short_audio_is_one_call():
    calls = []
    y = np.zeros(HOP_LENGTH * 10)
    f0, _, _ = _pyin_chunked(_fake_librosa(calls), np, y, SR, 40.0, 400.0)
    assert calls == [len(y)]
    assert len(f0) == 11


@pytest.mark.parametrize("extra", [1000, 1, 0, 5 * HOP_LENGTH])  # 最後のチャンクが極端に短い場合も
def test_long_audio_chunks_match_unsplit(monkeypatch, extra):
    monkeypatch.setattr(pyin_pitch, "PYIN_CHUNK_SECONDS", 1)
    monkeypatch.setattr(pyin_pitch, "PYIN_CHUNK_OVERLAP_SECONDS", 0.5)
    y = np.arange(SR * 3 + extra, dtype=float)
    whole = _fake_librosa([]).pyin(y)
    calls = []
    f0, voiced, prob = _pyin_chunked(_fake_librosa(calls), np, y, SR, 40.0, 400.0)
    assert len(calls) > 1 and max(calls) <= 2 * SR  # 1チャンク + 前後の重なり
    assert len(f0) == len(voiced) == len(prob) == 1 + len(y) // HOP_LENGTH
    np.testing.assert_array_equal(f0, whole[0])  # フレーム位置が一括処理と完全に揃う
    np.testing.assert_allclose(prob, whole[2])


def test_sustained_tone_across_boundaries_matches_unsplit(monkeypatch):
    librosa = pytest.importorskip("librosa")
    monkeypatch.setattr(pyin_pitch, "PYIN_CHUNK_SECONDS", 2)
    monkeypatch.setattr(pyin_pitch, "PYIN_CHUNK_OVERLAP_SECONDS", 1)
    t = np.arange(int(SR * 7.3)) / SR
    y = (0.5 * np.sin(2 * np.pi * 55.0 * t) + 0.2 * np.sin(2 * np.pi * 110.0 * t)).astype(np.float32)
    fmin, fmax = librosa.note_to_hz("B0"), librosa.note_to_hz("G4")
    monkeypatch.setattr(pyin_pitch, "PYIN_CHUNK_SECONDS", 1000)
    whole = _pyin_chunked(librosa, np, y, SR, fmin, fmax)
    monkeypatch.setattr(pyin_pitch, "PYIN_CHUNK_SECONDS", 2)
    f0, voiced, _ = _pyin_chunked(librosa, np, y, SR, fmin, fmax)
    assert len(f0) == len(whole[0])
    # 境界付近（2秒・4秒・6秒）でも一括処理と同じ判定・同じ音程
    for boundary in (2, 4, 6):
        i = int(boundary * SR) // HOP_LENGTH
        sl = slice(i - 12, i + 12)
        assert voiced[sl].all() and whole[1][sl].all()
        np.testing.assert_allclose(f0[sl], whole[0][sl], rtol=0.01)
        np.testing.assert_allclose(f0[sl], 55.0, rtol=0.03)


def test_notes_across_chunk_boundary_match_unsplit(monkeypatch):
    pytest.importorskip("librosa")
    t = np.arange(int(SR * 5.0)) / SR
    y = (0.5 * np.sin(2 * np.pi * 55.0 * t)).astype(np.float32)
    monkeypatch.setattr(pyin_pitch, "PYIN_CHUNK_SECONDS", 1000)
    whole, _ = pyin_pitch.detect_notes(y, SR, min_duration=0.05)
    monkeypatch.setattr(pyin_pitch, "PYIN_CHUNK_SECONDS", 2)
    monkeypatch.setattr(pyin_pitch, "PYIN_CHUNK_OVERLAP_SECONDS", 1)
    chunked, _ = pyin_pitch.detect_notes(y, SR, min_duration=0.05)
    assert whole and {n.midi for n in chunked} == {33}
    # 境界（2秒・4秒）で音が割れたり二重に出たりしない: 一括処理と同じ数で、区間が重ならない
    assert len(chunked) == len(whole)
    for a, b in zip(chunked, chunked[1:]):
        assert a.start + a.duration <= b.start + 1e-9
