"""実曲に近い合成ベースラインで、CLI 全体（--no-separate）を通す総合スモークテスト。

ウォーキングベース風（スタッカートとレガートが混在）で、BPM とリズムを変えて確認する。
音源はテスト中に生成し、コミットしない。Demucs・Basic Pitch は使わない（pYIN のみ）。
音程の一致率に加えて、拍位置（開始時刻が拍のグリッドに載っていること）も検証する。
"""
import wave

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("librosa")

from bass_tab import cli
from bass_tab.debug_output import read_notes_csv

SR = 22050
LEAD_SECONDS = 0.4
CUTOFF_HZ = 600.0
MIN_PITCH_MATCH = 0.85  # 期待どおりの音高で検出された音の割合の下限
BEAT_TOLERANCE_SEC = 0.06  # 拍位置の許容ずれ（秒）

# (名前, BPM, [(開始拍, 長さ拍, MIDI), ...])。長さ < 1 拍はスタッカート、1 拍はレガート
CASES = [
    (
        "walking_80",
        80,
        [(0, 1, 28), (1, 0.5, 31), (2, 1, 33), (3, 0.5, 31), (4, 1, 29), (5, 0.5, 33), (6, 1, 35), (7, 0.5, 33)],
    ),
    (
        "walking_100",
        100,
        [(0, 1, 33), (1, 0.5, 36), (2, 1, 38), (3, 1, 36), (4, 0.5, 34), (5, 1, 38), (6, 0.5, 40), (7, 1, 38)],
    ),
    (
        "eighths_130",
        130,
        [(i * 0.5, 0.5, m) for i, m in enumerate([33, 36, 38, 36, 35, 38, 40, 38, 33, 36, 41, 40])],
    ),
]


def synth_bass_note(midi, seconds):
    """ノコギリ波（1/k）に2次ローパスをかけ、指数減衰させたベース音。"""
    freq = 440.0 * 2 ** ((midi - 69) / 12)
    t = np.arange(int(seconds * SR)) / SR
    y = np.zeros_like(t)
    k = 1
    while freq * k < SR / 2:
        y += 1.0 / k / (1.0 + (freq * k / CUTOFF_HZ) ** 2) * np.sin(2 * np.pi * freq * k * t)
        k += 1
    env = np.minimum(1.0, t / 0.005) * np.exp(-t * 2.0)
    env *= np.minimum(1.0, (seconds - t) / 0.02)
    return 0.5 * y * env / max(1e-9, np.max(np.abs(y)))


def synth_line(bpm, events):
    """(波形, [(開始秒, MIDI)]) を返す。音が鳴る長さは、拍の長さの 80%（スタッカートは 60%）。"""
    beat = 60.0 / bpm
    total = LEAD_SECONDS + (max(b + d for b, d, _ in events) + 0.5) * beat
    y = np.zeros(int(total * SR))
    expected = []
    for b, d, midi in events:
        start = LEAD_SECONDS + b * beat
        seconds = d * beat * (0.6 if d < 1 else 0.85)
        note = synth_bass_note(midi, seconds)
        i = int(start * SR)
        y[i : i + len(note)] += note
        expected.append((start, midi))
    y += np.random.default_rng(0).normal(0, 0.003, len(y))
    return y, expected


def write_wav(path, y):
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return path


@pytest.mark.parametrize("name,bpm,events", CASES, ids=[c[0] for c in CASES])
def test_cli_no_separate_on_walking_bass(tmp_path, name, bpm, events):
    y, expected = synth_line(bpm, events)
    wav = write_wav(tmp_path / "bass.wav", y)
    out = tmp_path / "out.txt"
    debug = tmp_path / "dbg"

    rc = cli.main([str(wav), "--no-separate", "--bpm", str(bpm), "-q", "-o", str(out), "--debug-dir", str(debug)])

    assert rc == 0
    tab = out.read_text(encoding="utf-8")
    assert tab.strip()
    assert any(ch.isdigit() for ch in tab)  # フレット番号が出ている

    notes = read_notes_csv(debug / "notes_clean.csv")
    # ノート数：期待より極端に多くも少なくもならない
    assert len(expected) - 2 <= len(notes) <= len(expected) + 2, f"{name}: {len(notes)} notes"

    beat = 60.0 / bpm
    pitch_ok = beat_ok = 0
    for start, midi in expected:
        near = [n for n in notes if abs(n.start - start) <= BEAT_TOLERANCE_SEC]
        if near:
            beat_ok += 1
            if any(n.midi == midi for n in near):
                pitch_ok += 1
    n = len(expected)
    assert pitch_ok >= MIN_PITCH_MATCH * n, f"{name}: pitch {pitch_ok}/{n}"
    assert beat_ok >= MIN_PITCH_MATCH * n, f"{name}: beat {beat_ok}/{n}"

    # 拍位置：検出した全ノートの開始が、半拍グリッドから許容内に収まる
    for note in notes:
        pos = (note.start - LEAD_SECONDS) / (beat / 2)
        assert abs(pos - round(pos)) * (beat / 2) <= BEAT_TOLERANCE_SEC, f"{name}: off-grid {note}"
