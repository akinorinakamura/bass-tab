"""実際のベースに近い合成音（減衰するノコギリ波＋ローパス）での pYIN 精度テスト。

音源ファイルはコミットせず、テスト内で生成する。Demucs・Basic Pitch は使わない。
回帰を検知するため、音程の一致率と開始時刻のずれに下限・許容値を設ける。
"""
import wave

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("librosa")

from bass_tab.transcribe import transcribe

SR = 22050
NOTE_SECONDS = 0.5
GAP_SECONDS = 0.1
LEAD_SECONDS = 0.3
CUTOFF_HZ = 600.0  # ローパスの肩（ベースらしく高域を落とす）
START_TOLERANCE = 0.05  # 開始時刻の許容ずれ（秒）
MIN_MATCH_RATIO = 0.9  # 音程が期待どおりの音の割合の下限

PHRASES = {
    "low_range": [28, 29, 31, 33, 31, 29, 28, 30],  # E1〜A1
    "repeated": [33] * 6,  # A1 の連打
    "leaps": [28, 40, 31, 43, 33, 38, 28, 43],  # E1〜G2 の大きな跳躍
}


def synth_bass_note(midi, seconds=NOTE_SECONDS):
    """ノコギリ波（全倍音が 1/k）にローパスをかけ、指数減衰させたベース音。"""
    freq = 440.0 * 2 ** ((midi - 69) / 12)
    t = np.arange(int(seconds * SR)) / SR
    y = np.zeros_like(t)
    k = 1
    while freq * k < SR / 2:
        gain = 1.0 / k / (1.0 + (freq * k / CUTOFF_HZ) ** 2)  # 1/k のノコギリ + 2次ローパス
        y += gain * np.sin(2 * np.pi * freq * k * t)
        k += 1
    env = np.minimum(1.0, t / 0.005) * np.exp(-t * 2.0)
    env *= np.minimum(1.0, (seconds - t) / 0.02)
    return 0.5 * y * env / max(1e-9, np.max(np.abs(y)))


def synth_phrase(pitches):
    """(波形, 各音の開始秒) を返す。"""
    parts = [np.zeros(int(LEAD_SECONDS * SR))]
    starts, pos = [], int(LEAD_SECONDS * SR)
    for p in pitches:
        starts.append(pos / SR)
        parts.append(synth_bass_note(p))
        parts.append(np.zeros(int(GAP_SECONDS * SR)))
        pos += int(NOTE_SECONDS * SR) + int(GAP_SECONDS * SR)
    y = np.concatenate(parts + [np.zeros(int(0.3 * SR))])
    y = y + np.random.default_rng(0).normal(0, 0.003, len(y))
    return y, starts


def write_wav(path, y):
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return path


@pytest.mark.parametrize("name", list(PHRASES))
def test_synth_phrase_pitches_and_onsets(tmp_path, name):
    pitches = PHRASES[name]
    y, starts = synth_phrase(pitches)
    notes = transcribe(write_wav(tmp_path / "b.wav", y))

    # 数：期待より極端に多くも少なくもならない
    assert len(pitches) - 1 <= len(notes) <= len(pitches) + 2

    matched = 0
    for want_t, want_m in zip(starts, pitches):
        near = [n for n in notes if abs(n.start - want_t) <= START_TOLERANCE]
        if any(n.midi == want_m for n in near):
            matched += 1
    assert matched >= MIN_MATCH_RATIO * len(pitches), f"{name}: {matched}/{len(pitches)}"

    # 範囲外の音（オクターブ誤りなど）が出ていない
    assert all(min(pitches) <= n.midi <= max(pitches) for n in notes)
