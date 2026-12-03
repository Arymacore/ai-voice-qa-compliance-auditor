"""
test_ingestion.py

Basic tests for the Sprint 1 ingestion pipeline. Covers the text-transcript
path fully (no API key needed). The audio path isn't unit-tested here since
calling the real Whisper API requires a paid key and network access a test
suite shouldn't depend on.
"""
from types import SimpleNamespace

import src.ingestion.transcriber as transcriber

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.file_validator import validate_file, MAX_FILE_SIZE_BYTES
from src.ingestion.pipeline import ingest_call, IngestionError

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


def test_validate_existing_text_file():
    result = validate_file(SAMPLE_DIR / "call_001_compliant.txt")
    assert result.is_valid
    assert result.file_type == "text"


def test_validate_missing_file():
    result = validate_file(SAMPLE_DIR / "does_not_exist.txt")
    assert not result.is_valid
    assert "does not exist" in result.error


def test_validate_unsupported_extension(tmp_path):
    bad_file = tmp_path / "call.pdf"
    bad_file.write_text("not a real transcript")
    result = validate_file(bad_file)
    assert not result.is_valid
    assert "Unsupported file type" in result.error


def test_validate_empty_file(tmp_path):
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("")
    result = validate_file(empty_file)
    assert not result.is_valid
    assert "empty" in result.error


def test_validate_oversized_file(tmp_path):
    big_file = tmp_path / "big.txt"
    big_file.write_bytes(b"a" * (MAX_FILE_SIZE_BYTES + 1))
    result = validate_file(big_file)
    assert not result.is_valid
    assert "size limit" in result.error


def test_ingest_text_transcript_end_to_end():
    result = ingest_call(SAMPLE_DIR / "call_001_compliant.txt")
    assert result.provider == "pre-transcribed"
    assert "debt collector" in result.text
    assert len(result.text) > 0


def test_ingest_raises_on_missing_file():
    with pytest.raises(IngestionError):
        ingest_call(SAMPLE_DIR / "nope.txt")



def test_audio_transcription_formats_diarized_speakers(tmp_path, monkeypatch):
    audio_file = tmp_path / "sample.mp3"
    audio_file.write_bytes(b"fake audio data")

    response = SimpleNamespace(
        text="Hello there Hi Okay",
        duration=12.5,
        segments=[
            SimpleNamespace(
                speaker="speaker_0",
                start=0.0,
                end=1.0,
                text="Hello",
            ),
            SimpleNamespace(
                speaker="speaker_0",
                start=1.0,
                end=2.0,
                text="there",
            ),
            SimpleNamespace(
                speaker="speaker_1",
                start=2.1,
                end=3.0,
                text="Hi",
            ),
            SimpleNamespace(
                speaker="speaker_0",
                start=3.1,
                end=4.0,
                text="Okay",
            ),
        ],
    )

    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return response

    fake_client = SimpleNamespace(
        audio=SimpleNamespace(
            transcriptions=SimpleNamespace(create=fake_create)
        )
    )

    monkeypatch.setattr(transcriber, "_get_client", lambda: fake_client)
    monkeypatch.setenv(
        "OPENAI_DIARIZATION_MODEL",
        "gpt-4o-transcribe-diarize",
    )

    result = transcriber.transcribe_audio(audio_file)

    assert result.text == (
        "Speaker 1: Hello there\n"
        "Speaker 2: Hi\n"
        "Speaker 1: Okay"
    )
    assert result.diarized is True
    assert result.provider == "gpt-4o-transcribe-diarize"
    assert result.duration == 12.5

    assert len(result.segments) == 4
    assert result.segments[0]["speaker_id"] == "speaker_0"
    assert result.segments[0]["speaker"] == "Speaker 1"
    assert result.segments[0]["start"] == 0.0
    assert result.segments[0]["end"] == 1.0

    assert captured["model"] == "gpt-4o-transcribe-diarize"
    assert captured["response_format"] == "diarized_json"
    assert captured["chunking_strategy"] == "auto"
    assert captured["file"].closed


def test_audio_transcription_uses_configured_model(tmp_path, monkeypatch):
    audio_file = tmp_path / "sample.mp3"
    audio_file.write_bytes(b"fake audio data")

    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            text="Hello",
            duration=2.0,
            segments=[
                SimpleNamespace(
                    speaker="speaker_A",
                    start=0.0,
                    end=2.0,
                    text="Hello",
                )
            ],
        )

    fake_client = SimpleNamespace(
        audio=SimpleNamespace(
            transcriptions=SimpleNamespace(create=fake_create)
        )
    )

    monkeypatch.setattr(transcriber, "_get_client", lambda: fake_client)
    monkeypatch.setenv(
        "OPENAI_DIARIZATION_MODEL",
        "custom-diarization-model",
    )

    result = transcriber.transcribe_audio(audio_file)

    assert captured["model"] == "custom-diarization-model"
    assert result.provider == "custom-diarization-model"


def test_audio_transcription_without_speaker_segments_is_unattributed(
    tmp_path,
    monkeypatch,
):
    audio_file = tmp_path / "sample.mp3"
    audio_file.write_bytes(b"fake audio data")

    response = SimpleNamespace(
        text="This is an unattributed transcript.",
        duration=5.0,
        segments=[],
    )

    fake_client = SimpleNamespace(
        audio=SimpleNamespace(
            transcriptions=SimpleNamespace(
                create=lambda **kwargs: response
            )
        )
    )

    monkeypatch.setattr(transcriber, "_get_client", lambda: fake_client)

    result = transcriber.transcribe_audio(audio_file)

    assert result.text == "This is an unattributed transcript."
    assert result.diarized is False
    assert result.segments is None
    assert result.duration == 5.0


def test_audio_transcription_preserves_speaker_order(tmp_path, monkeypatch):
    audio_file = tmp_path / "sample.mp3"
    audio_file.write_bytes(b"fake audio data")

    response = SimpleNamespace(
        text="First second third",
        duration=6.0,
        segments=[
            SimpleNamespace(
                speaker="voice_B",
                start=0.0,
                end=1.0,
                text="First",
            ),
            SimpleNamespace(
                speaker="voice_A",
                start=1.0,
                end=2.0,
                text="Second",
            ),
            SimpleNamespace(
                speaker="voice_B",
                start=2.0,
                end=3.0,
                text="Third",
            ),
        ],
    )

    fake_client = SimpleNamespace(
        audio=SimpleNamespace(
            transcriptions=SimpleNamespace(
                create=lambda **kwargs: response
            )
        )
    )

    monkeypatch.setattr(transcriber, "_get_client", lambda: fake_client)

    result = transcriber.transcribe_audio(audio_file)

    assert result.text == (
        "Speaker 1: First\n"
        "Speaker 2: Second\n"
        "Speaker 1: Third"
    )
    assert result.diarized is True
