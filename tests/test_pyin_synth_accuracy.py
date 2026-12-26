"""実際のベースに近い合成音（減衰するノコギリ波＋ローパス）での pYIN 精度テスト。

音源ファイルはコミットせず、テスト内で生成する。Demucs・Basic Pitch は使わない。
回帰を検知するため、音程の一致率と開始時刻のずれに下限・許容値を設ける。
"""
import wave

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("librosa")

from bass_tab import pyin_pitch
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


def synth_sustained(midi, depth=0.0, rate=0.0, burst=0.0, seconds=3.0):
    """伸ばした1音。``depth``/``rate`` は音量の揺れ、``burst`` は分離の残りを模した短い雑音。"""
    freq = 440.0 * 2 ** ((midi - 69) / 12)
    t = np.arange(int(seconds * SR)) / SR
    y = sum(np.sin(2 * np.pi * freq * k * t) / k / (1.0 + (freq * k / CUTOFF_HZ) ** 2) for k in range(1, 30))
    y *= np.minimum(1.0, t / 0.005) * np.exp(-t * 0.3) * np.minimum(1.0, (seconds - t) / 0.02)
    y = 0.5 * y / np.max(np.abs(y)) * (1 - depth / 2 + depth / 2 * np.cos(2 * np.pi * rate * t))
    rng = np.random.default_rng(0)
    length = int(0.03 * SR)
    for at in (1.0, 2.0):
        i = int(at * SR)
        y[i : i + length] += rng.normal(0, burst, length) * np.hanning(length)
    y = np.concatenate([np.zeros(int(LEAD_SECONDS * SR)), y, np.zeros(int(0.3 * SR))])
    return y + rng.normal(0, 0.003, len(y))


@pytest.mark.parametrize("midi", [28, 33, 40])
@pytest.mark.parametrize(
    "depth,rate,burst",
    [(0.0, 0, 0.0), (0.2, 5, 0.0), (0.0, 0, 0.05), (0.0, 0, 0.15)],
)
def test_sustained_note_is_not_split(tmp_path, midi, depth, rate, burst):
    notes = transcribe(write_wav(tmp_path / "s.wav", synth_sustained(midi, depth, rate, burst)))
    assert [n.midi for n in notes] == [midi], [(round(n.start, 2), round(n.duration, 2), n.midi) for n in notes]


def use_all_onsets(monkeypatch):
    """誤検出を除かない（変更前と同じ）区切り方にする。"""
    monkeypatch.setattr(pyin_pitch, "rising_onsets", lambda onsets, rms: list(onsets))


@pytest.mark.parametrize("midi", [28, 33, 40])
@pytest.mark.parametrize("burst", [0.05, 0.15])
def test_sustained_note_is_split_when_all_onsets_are_used(tmp_path, monkeypatch, midi, burst):
    """再現の確認：全オンセットで区切ると、雑音の位置で1音が3音に分かれる。"""
    use_all_onsets(monkeypatch)
    notes = transcribe(write_wav(tmp_path / "s.wav", synth_sustained(midi, burst=burst)))
    assert [n.midi for n in notes] == [midi] * 3


@pytest.mark.parametrize("midi", [28, 33, 40])
@pytest.mark.parametrize("level", [1.0, 0.6])  # 0.6 は弱めの弾き直し
def test_repeated_notes_without_silence_stay_split(tmp_path, midi, level):
    parts = [np.zeros(int(LEAD_SECONDS * SR))]
    parts += [synth_bass_note(midi) * (level if i % 2 else 1.0) for i in range(4)]
    y = np.concatenate(parts + [np.zeros(int(0.3 * SR))])
    y = y + np.random.default_rng(0).normal(0, 0.003, len(y))
    notes = transcribe(write_wav(tmp_path / "r.wav", y))
    assert [n.midi for n in notes] == [midi] * 4


def synth_replucked(midi, seconds, decay, mute, level, residual, count=4):
    """同じ音を ``count`` 回弾き直す。偶数番目は ``level`` 倍の強さ。

    各音の末尾 ``mute`` 秒がミュートで、その間は振幅が ``residual`` 倍だけ残る。
    """
    freq = 440.0 * 2 ** ((midi - 69) / 12)
    t = np.arange(int(seconds * SR)) / SR
    y = sum(np.sin(2 * np.pi * freq * k * t) / k / (1.0 + (freq * k / CUTOFF_HZ) ** 2) for k in range(1, 30))
    y *= np.minimum(1.0, t / 0.005) * np.exp(-t * decay)
    y = 0.5 * y / np.max(np.abs(y))
    y[len(y) - int(mute * SR) :] *= residual
    parts = [np.zeros(int(LEAD_SECONDS * SR))]
    parts += [y * (level if i % 2 else 1.0) for i in range(count)]
    parts[-1][-44:] *= np.linspace(1, 0, 44)
    y = np.concatenate(parts + [np.zeros(int(0.3 * SR))])
    return y + np.random.default_rng(0).normal(0, 0.003, len(y))


def boundaries_found(tmp_path, midi, seconds, decay, mute, level, residual):
    """弾き直しの3か所のうち、音符の開始になった番号の一覧。"""
    y = synth_replucked(midi, seconds, decay, mute, level, residual)
    notes = transcribe(write_wav(tmp_path / "m.wav", y))
    assert all(n.midi == midi for n in notes)
    return [i for i in range(1, 4) if any(abs(n.start - LEAD_SECONDS - seconds * i) <= START_TOLERANCE for n in notes)]


# (midi, 音の長さ, 減衰, ミュート秒, 弱い方の強さ, ミュート中に残る振幅)
REPLUCKED = [
    (28, 0.25, 0.3, 0.002, 1.0, 0.3),
    (28, 0.25, 0.3, 0.003, 1.0, 0.6),
    (28, 0.2, 2.0, 0.01, 0.6, 0.6),
    (33, 0.25, 2.0, 0.003, 0.6, 0.6),
    (33, 0.2, 2.0, 0.01, 1.0, 0.6),
    (36, 0.3, 0.3, 0.002, 1.0, 0.9),
    (40, 0.25, 0.3, 0.002, 1.0, 0.0),
    (40, 0.2, 0.3, 0.003, 0.6, 0.6),
    (40, 0.2, 2.0, 0.002, 0.6, 0.3),
    (43, 0.3, 0.3, 0.01, 0.6, 0.9),
]


@pytest.mark.parametrize("case", REPLUCKED)
def test_replucked_notes_with_short_or_shallow_mute_stay_split(tmp_path, case):
    assert boundaries_found(tmp_path, *case) == [1, 2, 3]


@pytest.mark.xfail(strict=True, reason="限界：残る振幅が大きく極短のミュートは、全オンセットなら区切れるがつながる")
def test_replucked_known_limit(tmp_path):
    assert boundaries_found(tmp_path, 28, 0.3, 0.3, 0.002, 1.0, 0.9) == [1, 2, 3]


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
