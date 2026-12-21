from bass_tab.cli import PipelineConfig, build_parser, run_pipeline
from bass_tab.debug_output import format_summary
from bass_tab.models import Note
from bass_tab.mono_trim import trim_overlaps


def test_overlap_is_cut_at_next_start():
    notes = [Note(0.0, 1.0, 40), Note(0.5, 0.5, 45)]
    out, n = trim_overlaps(notes)
    assert n == 1
    assert (out[0].start, out[0].duration, out[0].midi) == (0.0, 0.5, 40)
    assert out[1] == notes[1]


def test_non_overlapping_unchanged():
    notes = [Note(0.0, 0.5, 40), Note(0.5, 0.5, 45), Note(2.0, 0.5, 47)]
    assert trim_overlaps(notes) == (notes, 0)


def test_chord_same_start_not_cut_each_other():
    notes = [Note(0.0, 1.0, 40), Note(0.0, 1.0, 47)]
    assert trim_overlaps(notes) == (notes, 0)


def test_chord_cut_by_next_note_and_empty():
    out, n = trim_overlaps([Note(0.0, 2.0, 40), Note(0.0, 2.0, 47), Note(1.0, 0.5, 45)])
    assert n == 2
    assert [x.duration for x in out[:2]] == [1.0, 1.0]
    assert trim_overlaps([]) == ([], 0)


def test_summary_shows_count():
    text = format_summary(note_count=1, unplayable_count=0, bpm=100, bpm_auto=False, overlap_trimmed_count=3)
    assert "重なりを切り詰め: 3件" in text
    assert "切り詰め" not in format_summary(note_count=1, unplayable_count=0, bpm=100, bpm_auto=False)


def test_mono_flag_default_off():
    assert build_parser().parse_args(["a.wav"]).mono is False
    assert build_parser().parse_args(["a.wav", "--mono"]).mono is True


def test_pipeline_mono_only_when_enabled():
    notes = [Note(0.0, 1.0, 40), Note(0.5, 0.5, 45)]
    off = run_pipeline("x.wav", list(notes), PipelineConfig(bpm=120.0, quiet=True))
    on = run_pipeline("x.wav", list(notes), PipelineConfig(bpm=120.0, quiet=True, mono=True))
    assert off.overlap_trimmed == 0 and off.notes == notes
    assert on.overlap_trimmed == 1 and on.notes[0].duration == 0.5
