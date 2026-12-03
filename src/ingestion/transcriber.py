
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


class TranscriptionError(Exception):
    """Raised when audio or text transcription fails."""


@dataclass
class TranscriptionResult:
    text: str
    source_file: str
    provider: str = "whisper-1"
    segments: list[dict] | None = None
    duration: float | None = None
    diarized: bool = False


def _get_client():
    if OpenAI is None:
        raise TranscriptionError(
            "The OpenAI package is not installed. Install the project requirements."
        )

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise TranscriptionError(
            "OPENAI_API_KEY is not configured. Add it to your environment."
        )

    return OpenAI(api_key=api_key)


def _format_diarized_segments(response) -> tuple[str, list[dict]]:
    """Convert API speaker IDs into stable, neutral transcript labels."""
    response_segments = getattr(response, "segments", None)

    if not response_segments:
        return "", []

    speaker_labels: dict[str, str] = {}
    formatted_segments: list[dict] = []
    transcript_lines: list[str] = []

    for segment in response_segments:
        speaker_id = getattr(segment, "speaker", None)
        segment_text = str(getattr(segment, "text", "") or "").strip()

        if not speaker_id or not segment_text:
            continue

        speaker_id = str(speaker_id)

        if speaker_id not in speaker_labels:
            speaker_labels[speaker_id] = f"Speaker {len(speaker_labels) + 1}"

        speaker_label = speaker_labels[speaker_id]

        formatted_segments.append(
            {
                "speaker_id": speaker_id,
                "speaker": speaker_label,
                "start": getattr(segment, "start", None),
                "end": getattr(segment, "end", None),
                "text": segment_text,
            }
        )

        # Join consecutive segments from the same speaker into one line.
        line = f"{speaker_label}: {segment_text}"
        if transcript_lines and transcript_lines[-1].startswith(
            f"{speaker_label}: "
        ):
            transcript_lines[-1] += f" {segment_text}"
        else:
            transcript_lines.append(line)

    return "\n".join(transcript_lines), formatted_segments


def transcribe_audio(file_path):
    path = Path(file_path)
    if not path.is_file():
        raise TranscriptionError(f"Audio file not found: {path}")

    client = _get_client()
    model = os.environ.get(
        "OPENAI_DIARIZATION_MODEL",
        "gpt-4o-transcribe-diarize",
    )

    try:
        with open(path, "rb") as audio_file:
            response = client.audio.transcriptions.create(
                model=model,
                file=audio_file,
                response_format="diarized_json",
                chunking_strategy="auto",
            )
    except Exception as exc:
        raise TranscriptionError(
            f"Audio transcription failed: {exc}"
        ) from exc

    transcript, segments = _format_diarized_segments(response)

    # If the provider returns no usable speaker segments, preserve its text.
    # Downstream analysis must treat this as unattributed, not as Agent speech.
    if not transcript:
        transcript = str(getattr(response, "text", "") or "").strip()

    if not transcript:
        raise TranscriptionError(
            "The transcription provider returned no usable transcript."
        )

    return TranscriptionResult(
        text=transcript,
        source_file=str(path),
        provider=model,
        segments=segments or None,
        duration=getattr(response, "duration", None),
        diarized=bool(segments),
    )


def read_text_transcript(file_path):
    path = Path(file_path)
    text = path.read_text(encoding="utf-8").strip()

    if not text:
        raise TranscriptionError("The transcript file is empty.")

    return TranscriptionResult(
        text=text,
        source_file=str(path),
        provider="pre-transcribed",
    )
