"""pYIN による音程検出のテスト。重いモデルではないので本物の librosa を使う。"""
import wave

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("librosa")

from bass_tab.transcribe import transcribe

SR = 22050
BPM = 124
EIGHTH = 60.0 / BPM / 2
# 基音が弱く倍音が強い（実曲の分離ステムに近い）
HARMONICS = [(1, 0.3), (2, 1.0), (3, 0.5), (4, 0.25)]


def _tone(midi, seconds):
    freq = 440.0 * 2 ** ((midi - 69) / 12)
    t = np.arange(int(seconds * SR)) / SR
    y = sum(a * np.sin(2 * np.pi * freq * k * t) for k, a in HARMONICS)
    env = np.minimum(1.0, t / 0.005) * np.exp(-t * 1.5)
    env *= np.minimum(1.0, (seconds - t) / 0.02)  # 末尾の短いリリース
    return 0.3 * y * env


def _synth(pitches, silent_start=0.0, silent_after=None, silent_seconds=0.0):
    """8分音符の並び。``None`` は休符。戻り値は (波形, 各音の開始秒)。"""
    rng = np.random.default_rng(0)
    parts, starts, t = [], [], 0.0
    if silent_start:
        parts.append(np.zeros(int(silent_start * SR)))
        t += silent_start
    for i, p in enumerate(pitches):
        n = int(EIGHTH * SR)
        seg = np.zeros(n)
        if p is not None:
            tone = _tone(p, EIGHTH * 0.92)
            seg[: len(tone)] = tone
            starts.append(t)
        parts.append(seg)
        t += n / SR
        if silent_after is not None and i == silent_after:
            parts.append(np.zeros(int(silent_seconds * SR)))
            t += int(silent_seconds * SR) / SR
    y = np.concatenate(parts)
    time = np.arange(len(y)) / SR
    y = y + rng.normal(0, 0.005, len(y)) + 0.02 * np.sin(2 * np.pi * 1318.5 * time)  # 雑音と高い音の漏れ
    return y, starts


def _write(path, y):
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return path


PITCHES = [33, 35, 36, 38, 40, 41, 43, 40, 38, 36, 35, 33, 36, 40, 43, 38]


def test_weak_fundamental_is_detected_without_octave_errors(tmp_path):
    y, starts = _synth(PITCHES)
    notes = transcribe(_write(tmp_path / "b.wav", y))
    correct = octave = 0
    for want_t, want_m in zip(starts, PITCHES):
        near = [n for n in notes if abs(n.start - want_t) <= 0.06]
        if any(n.midi == want_m for n in near):
            correct += 1
        elif any(n.midi % 12 == want_m % 12 for n in near):
            octave += 1
    assert correct >= 0.9 * len(PITCHES)
    assert octave < 0.1 * len(PITCHES)


def test_no_notes_in_bassless_region(tmp_path):
    y, _ = _synth(PITCHES, silent_start=2.0)
    notes = transcribe(_write(tmp_path / "b.wav", y))
    assert notes
    assert all(n.start >= 1.95 for n in notes)


def test_no_notes_in_bassless_gap(tmp_path):
    y, _ = _synth(PITCHES, silent_after=7, silent_seconds=2.0)
    gap_start, gap_end = 8 * EIGHTH + 0.05, 8 * EIGHTH + 1.95
    notes = transcribe(_write(tmp_path / "b.wav", y))
    assert not [n for n in notes if gap_start <= n.start <= gap_end]
    assert any(n.start > gap_end for n in notes)


def test_repeated_same_pitch_is_not_merged(tmp_path):
    y, starts = _synth([36] * 6)
    notes = transcribe(_write(tmp_path / "b.wav", y))
    assert len(notes) >= 5
    assert all(n.midi == 36 for n in notes)
    assert max(n.duration for n in notes) < EIGHTH * 1.5


def test_raw_out_is_filled(tmp_path):
    from bass_tab.transcribe import RawNote

    y, _ = _synth([36, 38])
    raw = []
    transcribe(_write(tmp_path / "b.wav", y), raw_out=raw)
    assert raw and all(isinstance(r, RawNote) for r in raw)


