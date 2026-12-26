import sys
import types
import wave

import pytest

from bass_tab.models import Note
from bass_tab.transcribe import (
    BASS_FRAME_THRESHOLD,
    BASS_MAX_FREQUENCY,
    BASS_MIN_FREQUENCY,
    BASS_ONSET_THRESHOLD,
    BasicPitchNotInstalledError,
    RawNote,
    TranscriptionError,
    clean_notes,
    filter_by_amplitude,
    filter_notes,
    to_monophonic,
    transcribe,
)


def _make_wav(path):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 100)
    return path


def _bp_transcribe(path, **kwargs):
    return transcribe(path, engine="basic-pitch", **kwargs)


def _fake_basic_pitch(monkeypatch, events):
    pkg = types.ModuleType("basic_pitch")
    mod = types.ModuleType("basic_pitch.inference")
    def predict(path, **kwargs):
        mod.calls.append(kwargs)
        return None, None, events

    mod.calls = []
    mod.predict = predict
    pkg.inference = mod
    monkeypatch.setitem(sys.modules, "basic_pitch", pkg)
    monkeypatch.setitem(sys.modules, "basic_pitch.inference", mod)


def test_filter_drops_out_of_range():
    notes = [Note(0, 0.5, 27), Note(1, 0.5, 28), Note(2, 0.5, 67), Note(3, 0.5, 90)]
    assert [n.midi for n in filter_notes(notes)] == [28, 67]


def test_filter_drops_short_notes():
    notes = [Note(0, 0.04, 40), Note(1, 0.05, 40), Note(2, 0.3, 40)]
    assert [n.start for n in filter_notes(notes)] == [1, 2]


def test_filter_keeps_chords_and_custom_thresholds():
    notes = [Note(0, 0.5, 40), Note(0, 0.5, 47)]
    assert len(filter_notes(notes)) == 2
    assert filter_notes(notes, max_midi=45) == [Note(0, 0.5, 40)]
    assert filter_notes([Note(0, 0.1, 40)], min_duration=0.2) == []


def test_transcribe_sorted_notes(tmp_path, monkeypatch):
    events = [
        (1.0, 1.5, 40, 0.8, None),
        (0.0, 0.5, 33, 0.9, None),
        (0.0, 0.5, 45, 0.7, None),
        (2.0, 2.01, 40, 0.5, None),  # 短すぎる
        (3.0, 3.5, 100, 0.5, None),  # 音域外
    ]
    _fake_basic_pitch(monkeypatch, events)
    notes = _bp_transcribe(_make_wav(tmp_path / "bass.wav"))
    assert notes == [Note(0.0, 0.5, 33), Note(1.0, 0.5, 40)]
    assert [n.start for n in notes] == sorted(n.start for n in notes)


def test_transcribe_transpose_keeps_notes_that_fit_after_shift(tmp_path, monkeypatch):
    from bass_tab.transcribe import TranscribeStats, transpose_notes

    events = [
        (0.0, 0.5, 24, 0.9, None),  # 元は音域外（E1=28未満）。+5 すると 29 で弾ける
        (1.0, 1.5, 40, 0.9, None),
        (2.0, 2.5, 65, 0.9, None),  # 元は音域内だが +5 すると 70 で範囲外
    ]
    _fake_basic_pitch(monkeypatch, events)
    wav = _make_wav(tmp_path / "bass.wav")
    stats = TranscribeStats()
    notes = _bp_transcribe(wav, transpose=5, stats=stats)
    assert [n.midi for n in notes] == [24, 40]  # 戻り値は移調前の音程
    assert stats.out_of_range == 1
    moved, out = transpose_notes(notes, 5)
    assert [n.midi for n in moved] == [29, 45] and out == 0
    # 検出器の周波数範囲も 5 半音ぶん下へずれる
    kwargs = sys.modules["basic_pitch.inference"].calls[-1]
    assert kwargs["minimum_frequency"] == pytest.approx(BASS_MIN_FREQUENCY * 2 ** (-5 / 12))
    assert kwargs["maximum_frequency"] == pytest.approx(BASS_MAX_FREQUENCY * 2 ** (-5 / 12))


def test_transcribe_transpose_zero_unchanged(tmp_path, monkeypatch):
    events = [(0.0, 0.5, 24, 0.9, None), (1.0, 1.5, 40, 0.9, None)]
    _fake_basic_pitch(monkeypatch, events)
    notes = _bp_transcribe(_make_wav(tmp_path / "bass.wav"), transpose=0)
    assert [n.midi for n in notes] == [40]
    kwargs = sys.modules["basic_pitch.inference"].calls[-1]
    assert kwargs["minimum_frequency"] == BASS_MIN_FREQUENCY
    assert kwargs["maximum_frequency"] == BASS_MAX_FREQUENCY


def test_transcribe_transpose_with_fold_octave(tmp_path, monkeypatch):
    from bass_tab.transcribe import transpose_notes

    events = [(0.0, 0.5, 20, 0.9, None), (1.0, 1.5, 24, 0.9, None)]
    _fake_basic_pitch(monkeypatch, events)
    notes = _bp_transcribe(_make_wav(tmp_path / "bass.wav"), transpose=5, fold_octave=True)
    # 24 は移調後に収まるのでそのまま。20 は ずらした音域(23〜)へ折り返す
    assert sorted(n.midi for n in notes) == [24, 32]
    moved, out = transpose_notes(notes, 5, fold_octave=True)
    assert out == 0 and all(28 <= n.midi <= 67 for n in moved)


def test_transcribe_not_installed(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "basic_pitch.inference", None)
    with pytest.raises(BasicPitchNotInstalledError, match=r'pip install "\.\[basic-pitch\]"'):
        _bp_transcribe(_make_wav(tmp_path / "bass.wav"))


def test_transcribe_wraps_model_error(tmp_path, monkeypatch):
    _fake_basic_pitch(monkeypatch, [])
    sys.modules["basic_pitch.inference"].predict = lambda p, **kw: 1 / 0
    with pytest.raises(TranscriptionError):
        _bp_transcribe(_make_wav(tmp_path / "bass.wav"))


def test_transcribe_keeps_predict_output_off_stdout(tmp_path, monkeypatch, capsys):
    _fake_basic_pitch(monkeypatch, [])

    def predict(path, **kwargs):
        print(f"Predicting MIDI for {path}...")
        return None, None, [(0.0, 0.5, 40, 0.8, None)]

    sys.modules["basic_pitch.inference"].predict = predict
    notes = _bp_transcribe(_make_wav(tmp_path / "bass.wav"))
    assert [n.midi for n in notes] == [40]
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Predicting MIDI for" in captured.err


def test_transcribe_restores_stdout_when_predict_fails(tmp_path, monkeypatch, capsys):
    _fake_basic_pitch(monkeypatch, [])

    def predict(path, **kwargs):
        print("Predicting MIDI for ...")
        raise RuntimeError("boom")

    sys.modules["basic_pitch.inference"].predict = predict
    before = sys.stdout
    with pytest.raises(TranscriptionError, match="boom"):
        _bp_transcribe(_make_wav(tmp_path / "bass.wav"))
    assert sys.stdout is before
    assert capsys.readouterr().out == ""


def test_clean_range_and_duration_boundaries():
    notes = [Note(0, 0.5, 27), Note(1, 0.5, 28), Note(2, 0.5, 67), Note(3, 0.5, 68),
             Note(4, 0.049, 40), Note(5, 0.05, 40)]
    assert [n.midi for n in clean_notes(notes)] == [28, 67, 40]


def test_clean_merges_close_same_pitch():
    notes = [Note(0, 0.5, 40), Note(0.53, 0.5, 40), Note(1.2, 0.5, 40), Note(0.2, 0.5, 45)]
    out = clean_notes(notes)
    assert [(n.start, n.midi) for n in out] == [(0, 40), (0.2, 45), (1.2, 40)]
    assert out[0].duration == pytest.approx(1.03)


def test_clean_keeps_short_fragments_that_merge_long_enough():
    out = clean_notes([Note(0, 0.03, 40), Note(0.04, 0.03, 40)])
    assert len(out) == 1
    assert out[0].duration == pytest.approx(0.07)


def test_clean_drops_lone_short_note():
    assert clean_notes([Note(0, 0.03, 40)]) == []


def test_clean_does_not_merge_far_or_different_pitch():
    assert len(clean_notes([Note(0, 0.5, 40), Note(0.54, 0.5, 40)])) == 2
    assert len(clean_notes([Note(0, 0.5, 40), Note(0.5, 0.5, 41)])) == 2


def test_clean_tuning_and_max_fret_change_range():
    five = (23, 28, 33, 38, 43)  # 5弦ベース
    notes = [Note(0, 0.5, 23), Note(1, 0.5, 27)]
    assert [n.midi for n in clean_notes(notes)] == []
    assert [n.midi for n in clean_notes(notes, tuning=five)] == [23, 27]
    assert clean_notes([Note(0, 0.5, 67)], max_fret=20) == []


def test_clean_sorts_and_handles_empty():
    assert clean_notes([]) == []
    out = clean_notes([Note(2, 0.5, 40), Note(0, 0.5, 45)])
    assert [n.start for n in out] == [0, 2]


def test_transcribe_reports_removed_count(tmp_path, monkeypatch, capsys):
    _fake_basic_pitch(monkeypatch, [(0.0, 0.5, 40, 0.8, None), (1.0, 1.5, 100, 0.8, None)])
    got = []
    _bp_transcribe(_make_wav(tmp_path / "bass.wav"), notify=lambda m, warning=False: got.append(m))
    assert len(got) == 1 and "1" in got[0]
    assert capsys.readouterr().err == ""


def test_transcribe_silent_without_notify(tmp_path, monkeypatch, capsys):
    _fake_basic_pitch(monkeypatch, [(0.0, 0.5, 40, 0.8, None), (1.0, 1.5, 100, 0.8, None)])
    _bp_transcribe(_make_wav(tmp_path / "bass.wav"))
    assert capsys.readouterr().err == ""


def test_transcribe_passes_bass_params_to_predict(tmp_path, monkeypatch):
    _fake_basic_pitch(monkeypatch, [])
    _bp_transcribe(_make_wav(tmp_path / "bass.wav"))
    assert sys.modules["basic_pitch.inference"].calls == [
        {
            "onset_threshold": BASS_ONSET_THRESHOLD,
            "frame_threshold": BASS_FRAME_THRESHOLD,
            "minimum_frequency": BASS_MIN_FREQUENCY,
            "maximum_frequency": BASS_MAX_FREQUENCY,
        }
    ]
    assert BASS_MIN_FREQUENCY == 30 and BASS_MAX_FREQUENCY == 400


def test_transcribe_drops_weak_and_octave_events(tmp_path, monkeypatch):
    events = [
        (0.0, 0.5, 40, 0.8, None),
        (0.0, 0.5, 52, 0.9, None),  # 1オクターブ上（倍音）
        (1.0, 1.5, 43, 0.05, None),  # 弱い
    ]
    _fake_basic_pitch(monkeypatch, events)
    assert _bp_transcribe(_make_wav(tmp_path / "bass.wav")) == [Note(0.0, 0.5, 40)]


def test_amplitude_filter():
    notes = [RawNote(0, 1, 40, 0.1), RawNote(1, 2, 40, 0.3), RawNote(2, 3, 40, 0.9)]
    assert [n.amplitude for n in filter_by_amplitude(notes)] == [0.3, 0.9]
    assert filter_by_amplitude(notes, min_amplitude=0.5) == [notes[2]]


def test_mono_keeps_stronger_of_overlapping():
    a, b = RawNote(0, 1, 40, 0.9), RawNote(0.5, 1.5, 43, 0.5)
    assert to_monophonic([a, b]) == [a]


def test_mono_same_strength_prefers_lower():
    a, b = RawNote(0, 1, 45, 0.82), RawNote(0, 1, 40, 0.80)
    assert to_monophonic([a, b]) == [b]


def test_mono_octave_up_removed_even_if_stronger():
    low, high = RawNote(0, 1, 40, 0.6), RawNote(0, 1, 52, 0.9)
    assert to_monophonic([high, low]) == [low]


def test_mono_octave_kept_when_not_overlapping_or_lower_is_weak():
    low, high = RawNote(0, 1, 40, 0.6), RawNote(1, 2, 52, 0.9)
    assert to_monophonic([low, high]) == [low, high]
    weak, strong = RawNote(0, 1, 40, 0.1), RawNote(0, 1, 52, 0.9)
    assert to_monophonic([weak, strong]) == [strong]


def test_mono_result_never_overlaps_and_sorted():
    notes = [RawNote(i * 0.3, i * 0.3 + 0.5, 40 + i % 5, 0.5 + 0.05 * (i % 3)) for i in range(20)]
    out = to_monophonic(notes)
    assert out
    for x, y in zip(out, out[1:]):
        assert x.end <= y.start + 1e-9
    assert to_monophonic([]) == []


def _to_monophonic_reference(notes, octave_ratio=0.5):
    """旧実装（二重ループ）。新実装との一致確認用。"""
    from bass_tab.transcribe import _EPS, SAME_STRENGTH_STEP, _overlaps

    items = list(notes)
    harmonic = set()
    for i, hi in enumerate(items):
        for lo in items:
            if (
                hi.midi - lo.midi in (12, 24)
                and lo.amplitude >= hi.amplitude * octave_ratio
                and _overlaps(hi, lo)
            ):
                harmonic.add(i)
                break
    candidates = [n for i, n in enumerate(items) if i not in harmonic]
    candidates.sort(
        key=lambda n: (-int(n.amplitude / SAME_STRENGTH_STEP + _EPS), n.midi, n.start)
    )
    chosen = []
    for n in candidates:
        if not any(_overlaps(n, c) for c in chosen):
            chosen.append(n)
    return sorted(chosen, key=lambda n: (n.start, n.midi))


def _random_raw_notes(rng, count, span):
    notes = []
    for _ in range(count):
        start = round(rng.uniform(0, span), 2)
        end = round(start + rng.uniform(0.05, 1.5), 2)
        notes.append(RawNote(start, end, rng.randint(28, 60), round(rng.uniform(0.1, 1.0), 2)))
    return notes


def test_to_monophonic_matches_reference_on_random_notes():
    import random

    rng = random.Random(0)
    for _ in range(200):
        notes = _random_raw_notes(rng, rng.randint(0, 40), 10)
        assert to_monophonic(notes) == _to_monophonic_reference(notes)


def test_to_monophonic_is_fast_for_many_notes():
    import random
    import time

    notes = _random_raw_notes(random.Random(1), 10000, 4000)
    t0 = time.perf_counter()
    to_monophonic(notes)
    assert time.perf_counter() - t0 < 5.0
