"""テスト用の合成ベース音源。標準ライブラリ（wave, struct, math）だけで正弦波のWAVを書く。"""
import math
import struct
import wave
from pathlib import Path

# E1 → A1 → D2 → G2（開放弦）
DEFAULT_MIDI_NOTES = (28, 33, 38, 43)


def midi_to_hz(midi: int) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def make_bass_wav(
    path,
    midi_notes=DEFAULT_MIDI_NOTES,
    bpm: float = 120.0,
    sample_rate: int = 22050,
    amplitude: float = 0.6,
) -> Path:
    """各音を1拍ずつ鳴らす16bit PCM モノラルWAVを ``path`` に書く。"""
    if bpm <= 0 or sample_rate <= 0 or not 0 < amplitude <= 1:
        raise ValueError("bpm・sample_rate・amplitude の値が不正です")
    beat_frames = int(round(sample_rate * 60.0 / bpm))
    fade = min(int(sample_rate * 0.005), beat_frames // 2)  # クリック音を避ける短いフェード
    frames = bytearray()
    for midi in midi_notes:
        hz = midi_to_hz(midi)
        for i in range(beat_frames):
            env = min(1.0, i / fade, (beat_frames - 1 - i) / fade) if fade else 1.0
            v = amplitude * env * math.sin(2 * math.pi * hz * i / sample_rate)
            frames += struct.pack("<h", int(v * 32767))
    path = Path(path)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(bytes(frames))
    return path
