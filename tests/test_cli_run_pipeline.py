"""run_pipeline が argparse に依存せず、設定オブジェクトだけで呼べることを確認する。"""
import pytest

from bass_tab import cli
from bass_tab.models import Note


def test_run_pipeline_from_notes_without_argparse():
    notes = [Note(start=0.0, duration=0.5, midi=40), Note(start=0.5, duration=0.5, midi=45)]
    config = cli.PipelineConfig(bpm=120.0, quiet=True)
    result = cli.run_pipeline("unused.wav", notes, config)
    assert isinstance(result.output, str)
    assert len(result.fingering.assignments) == 2
    assert result.bpm == 120.0


def test_run_pipeline_midi_output_is_bytes():
    notes = [Note(start=0.0, duration=0.5, midi=40)]
    result = cli.run_pipeline("unused.wav", notes, cli.PipelineConfig(bpm=120.0, midi_output=True, quiet=True))
    assert isinstance(result.output, bytes)


def test_run_pipeline_failure_raises_exit_with_code(capsys):
    config = cli.PipelineConfig(bpm=120.0, midi_output=True, quiet=True)
    with pytest.raises(cli._Exit) as exc:  # ノート0件のMIDIは作れない
        cli.run_pipeline("unused.wav", [], config)
    assert exc.value.code == cli.EXIT_PROCESSING_FAILED
    assert "TAB譜の作成に失敗しました" in capsys.readouterr().err
