"""検出したノート列を、確認用の単純な音（サイン波＋減衰）でモノラルWAVにする。純粋関数のみ。"""
import io
import math
import wave

import numpy as np

SAMPLE_RATE = 22050
MAX_PREVIEW_SECONDS = 3600.0  # これを超える長さは、メモリを使いすぎるので拒否する
MAX_NOTE_SYNTH_SECONDS = 8.0  # 1ノートの合成長の上限（減衰は約13時定数分で無視できる）
MAX_SYNTH_SAMPLES = 200_000_000  # 全ノートの合成サンプル数の合計の上限
PEAK = 0.9 # 正規化後の最大振幅（クリッピング防止）
ATTACK_SECONDS = 0.005
RELEASE_SECONDS = 0.01
DECAY_SECONDS = 0.6  # 振幅が 1/e になるまでの時間


def _midi_to_hz(midi: int) -> float:
    return 440.0 * 2.0 ** ((midi - 69) / 12)


def synthesize_preview(notes, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """ノート列を合成し、最大振幅 PEAK に正規化した float32 のモノラル波形を返す。

    長さは全ノートの終了時刻に合わせる。有効なノートが無いときは ValueError。
    """
    valid = [n for n in notes if n.duration > 0 and math.isfinite(n.start) and math.isfinite(n.duration)]
    if not valid:
        raise ValueError("プレビューを作るノートがありません")
    end = max(max(n.start, 0.0) + n.duration for n in valid)
    if end > MAX_PREVIEW_SECONDS:
        raise ValueError(f"プレビューが長すぎます（{MAX_PREVIEW_SECONDS:g} 秒まで）")
    total = max(1, round(end * sample_rate))
    spans = []
    synth_samples = 0
    for n in valid:
        first = round(max(n.start, 0.0) * sample_rate)
        length = max(1, round(min(n.duration, MAX_NOTE_SYNTH_SECONDS) * sample_rate))
        last = min(total, first + length)
        if first >= last:
            continue
        spans.append((n, first, last))
        synth_samples += last - first
        if synth_samples > MAX_SYNTH_SAMPLES:
            raise ValueError("プレビューのノートが多すぎます（合成量の上限を超えました）")
    out = np.zeros(total, dtype=np.float64)
    for n, first, last in spans:
        t = np.arange(last - first) / sample_rate
        # 減衰が無視できる長さで打ち切る。打ち切った場合はその終端に合わせてリリースをかける
        note_len = min(n.duration, MAX_NOTE_SYNTH_SECONDS)
        envelope = np.exp(-t / DECAY_SECONDS)
        envelope *= np.minimum(1.0, t / ATTACK_SECONDS)
        envelope *= np.minimum(1.0, (note_len - t) / RELEASE_SECONDS).clip(0.0, 1.0)
        out[first:last] += np.sin(2 * np.pi * _midi_to_hz(n.midi) * t) * envelope
    peak = float(np.max(np.abs(out)))
    if peak <= 0:
        raise ValueError("プレビューが無音になりました")
    return (out * (PEAK / peak)).astype(np.float32)


def to_wav_bytes(notes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """ノート列から16bitモノラルWAVのバイト列を作る。有効なノートが無いときは ValueError。"""
    samples = synthesize_preview(notes, sample_rate)
    pcm = np.clip(np.round(samples * 32767), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()
