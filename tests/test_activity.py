import random
import struct
import wave

import pytest

from bass_tab.activity import (
    drop_notes_in_silence,
    find_silent_regions,
    measure_rms,
)
from bass_tab.models import Note
from fixtures.synth import make_bass_wav

HOP = 0.1


def test_finds_long_quiet_region():
    rms = [0.001] * 20 + [0.5] * 30 + [0.002] * 5 + [0.5] * 10
    regions = find_silent_regions(rms, HOP)
    assert len(regions) == 1  # 後半の0.5秒の休みは短いので残す
    assert regions[0][0] == pytest.approx(0.0) and regions[0][1] == pytest.approx(2.0)


def test_no_regions_when_all_loud_or_all_silent_or_empty():
    assert find_silent_regions([0.5] * 50, HOP) == []
    assert find_silent_regions([0.0] * 50, HOP) == []
    assert find_silent_regions([], HOP) == []


def test_region_at_end_is_closed():
    regions = find_silent_regions([0.5] * 20 + [0.0] * 15, HOP)
    assert regions == [pytest.approx((2.0, 3.5))]


def test_threshold_is_relative_to_loudness():
    quiet_song = [0.01] * 20 + [0.0001] * 20  # 全体が小さくても相対的に判定する
    assert len(find_silent_regions(quiet_song, HOP)) == 1


def test_invalid_hop():
    with pytest.raises(ValueError):
        find_silent_regions([0.1], 0)


def test_drop_notes_in_silence():
    notes = [Note(0.5, 0.2, 33), Note(2.0, 0.2, 33), Note(3.0, 0.2, 38)]
    kept = drop_notes_in_silence(notes, [(0.0, 2.0)])
    assert kept == notes[1:]  # 終了時刻ちょうどで始まるノートは残る


def test_drop_boundaries_start_inclusive_end_exclusive():
    regions = [(1.0, 2.0), (3.0, 4.0)]
    notes = [Note(t, 0.1, 33) for t in (0.99, 1.0, 1.99, 2.0, 3.0, 4.0)]
    kept = drop_notes_in_silence(notes, regions)
    assert [n.start for n in kept] == [0.99, 2.0, 4.0]


def test_drop_handles_unsorted_and_overlapping_regions():
    regions = [(3.0, 5.0), (0.0, 2.0), (1.0, 3.5), (6.0, 6.0)]
    notes = [Note(t, 0.1, 33) for t in (0.5, 2.5, 4.9, 5.0, 6.0)]
    kept = drop_notes_in_silence(notes, regions)
    assert [n.start for n in kept] == [5.0, 6.0]
    assert drop_notes_in_silence(notes, []) == notes


def test_drop_is_fast_for_large_inputs():
    import time

    regions = [(i * 10.0, i * 10.0 + 5.0) for i in range(10_000)]
    notes = [Note(i * 1.0, 0.1, 33) for i in range(100_000)]
    t0 = time.perf_counter()
    kept = drop_notes_in_silence(notes, regions)
    assert time.perf_counter() - t0 < 1.0
    assert len(kept) == 50_000


def test_synthetic_noise_then_bass(tmp_path):
    pytest.importorskip("librosa")
    bass = make_bass_wav(tmp_path / "b.wav", bpm=120.0, sample_rate=22050)
    with wave.open(str(bass)) as w:
        sr = w.getframerate()
        body = w.readframes(w.getnframes())
    rnd = random.Random(0)
    noise = b"".join(
        struct.pack("<h", int(rnd.uniform(-1, 1) * 0.01 * 32767)) for _ in range(sr * 3)
    )
    out = tmp_path / "mix.wav"
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(noise + body)
    rms, hop = measure_rms(out)
    regions = find_silent_regions(rms, hop)
    assert len(regions) == 1 and regions[0][0] == pytest.approx(0.0) and 2.8 < regions[0][1] <= 3.1
    notes = [Note(0.5, 0.3, 40), Note(3.0, 0.4, 28), Note(3.5, 0.4, 33)]
    assert drop_notes_in_silence(notes, regions) == notes[1:]
