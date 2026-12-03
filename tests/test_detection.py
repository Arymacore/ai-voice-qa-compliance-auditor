"""
test_detection.py

Tests for the Sprint 2 rule-based detection engine.
"""

import sys
from pathlib import Path

import json
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detection.detector import (
    analyze_file,
    analyze_transcript,
    analyze_diarized_transcript,
    extract_agent_text,
)
from src.detection.rules import ALL_RULES

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"

FULL_DISCLOSURES = (
    "Agent: This call may be recorded for quality assurance. "
    "My name is Sam. This is an attempt to collect a debt. "
    "You have the right to dispute this debt within 30 days."
)


def _result(report, rule_id):
    return next(r for r in report.results if r.rule_id == rule_id)


def test_compliant_call_passes():
    report = analyze_file(SAMPLE_DIR / "call_001_compliant.txt")
    assert report.status == "PASS"
    assert report.score == 100
    assert report.failures == []


def test_noncompliant_call_fails():
    report = analyze_file(SAMPLE_DIR / "call_002_noncompliant.txt")
    assert report.status == "FAIL"
    assert report.score == 0
    assert len(report.failures) == 6


def test_evidence_is_captured_for_violations():
    report = analyze_file(SAMPLE_DIR / "call_002_noncompliant.txt")
    assert "escalate" in _result(report, "P1").evidence.lower()


def test_customer_speech_is_ignored():
    transcript = FULL_DISCLOSURES + "\nCustomer: Fine, I'll pay right now or you will be arrested?"
    report = analyze_transcript(transcript)
    assert _result(report, "P1").passed
    assert _result(report, "P2").passed
    assert report.status == "PASS"


def test_unlabeled_transcript_is_not_assumed_to_be_agent():
    text = "You better pay or you will be arrested."

    assert extract_agent_text(text) == ""

    report = analyze_transcript(text)

    assert report.status == "REVIEW"
    assert report.score is None
    assert report.results == []
    assert report.attribution_verified is False
    assert "No explicitly labelled Agent speech" in report.attribution_error


def test_neutral_diarized_speakers_are_not_assumed_to_be_agent():
    transcript = (
        "Speaker 1: This call may be recorded.\n"
        "Speaker 2: I dispute this debt.\n"
        "Speaker 1: My name is Sam."
    )

    report = analyze_transcript(transcript)

    assert extract_agent_text(transcript) == ""
    assert report.status == "REVIEW"
    assert report.score is None
    assert report.results == []
    assert report.attribution_verified is False


def test_matching_is_case_insensitive():
    report = analyze_transcript("Agent: THIS CALL MAY BE RECORDED.")
    assert _result(report, "R1").passed


def test_missing_only_minor_rule_is_review():
    transcript = (
        "Agent: This call may be recorded. This is an attempt to collect a debt. "
        "You have the right to dispute this debt."
    )
    report = analyze_transcript(transcript)
    assert _result(report, "R4").passed is False  # no agent name given
    assert report.status == "REVIEW"
    assert 0 < report.score < 100


def test_utf8_bom_does_not_hide_first_agent_statement():
    transcript = (
        "\ufeffAgent: This call may be recorded for quality assurance. "
        "My name is Jordan. This is an attempt to collect a debt. "
        "You have the right to dispute this debt within 30 days."
    )

    agent_text = extract_agent_text(transcript)
    report = analyze_transcript(transcript)

    assert agent_text.startswith("This call may be recorded")
    assert _result(report, "R1").passed
    assert _result(report, "R1").evidence == "may be recorded"
    assert report.status == "PASS"

# ---------- diarized speaker attribution ----------

def _diarized_segments():
    return [
        {
            "speaker_id": "speaker_0",
            "speaker": "Speaker 1",
            "start": 0.0,
            "end": 2.0,
            "text": "Hello. I'm a debt collector.",
        },
        {
            "speaker_id": "speaker_1",
            "speaker": "Speaker 2",
            "start": 2.0,
            "end": 4.0,
            "text": "I'm the account holder. You better pay or you will be arrested.",
        },
        {
            "speaker_id": "speaker_0",
            "speaker": "Speaker 1",
            "start": 4.0,
            "end": 6.0,
            "text": "This call may be recorded.",
        },
    ]


def _diarized_reply(agent_role=True, customer_role=True):
    speaker_roles = {
        "Speaker 1": (
            {
                "role": "agent",
                "evidence": "I'm a debt collector.",
            }
            if agent_role
            else {
                "role": "unknown",
                "evidence": None,
            }
        ),
        "Speaker 2": (
            {
                "role": "customer",
                "evidence": "I'm the account holder.",
            }
            if customer_role
            else {
                "role": "unknown",
                "evidence": None,
            }
        ),
    }

    results = {
        rule.rule_id: {
            "satisfied": True,
            "evidence": None,
        }
        for rule in ALL_RULES
    }

    results["R1"] = {
        "satisfied": True,
        "evidence": "This call may be recorded.",
    }
    results["R2"] = {
        "satisfied": True,
        "evidence": "I'm a debt collector.",
    }

    return json.dumps({
        "speaker_roles": speaker_roles,
        "results": results,
    })


def _diarized_fake_client(content=None, error=None):
    class Completions:
        def create(self, **kwargs):
            if error:
                raise error

            message = SimpleNamespace(content=content)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message)]
            )

    return SimpleNamespace(
        chat=SimpleNamespace(completions=Completions())
    )


def test_diarized_detector_verifies_roles_and_builds_attributed_transcript():
    client = _diarized_fake_client(content=_diarized_reply())

    report = analyze_diarized_transcript(
        _diarized_segments(),
        source_file="test_call.wav",
        use_llm=True,
        llm_client=client,
    )

    assert report.attribution_verified is True
    assert report.attributed_transcript is not None

    lines = report.attributed_transcript.splitlines()

    assert lines[0].startswith("Agent:")
    assert lines[1].startswith("Customer:")
    assert lines[2].startswith("Agent:")

    # No blank lines between speaker entries.
    assert all(line.strip() for line in lines)

    assert report.status != "REVIEW" or report.score is not None


def test_customer_threat_does_not_count_as_agent_violation():
    client = _diarized_fake_client(content=_diarized_reply())

    report = analyze_diarized_transcript(
        _diarized_segments(),
        use_llm=True,
        llm_client=client,
    )

    p1 = _result(report, "P1")

    # The threat is spoken by Speaker 2 (Customer), not Speaker 1 (Agent).
    assert p1.passed is True
    assert p1.evidence is None


def test_unverified_diarized_roles_return_review_without_score():
    client = _diarized_fake_client(
        content=_diarized_reply(agent_role=False)
    )

    report = analyze_diarized_transcript(
        _diarized_segments(),
        use_llm=True,
        llm_client=client,
    )

    assert report.status == "REVIEW"
    assert report.score is None
    assert report.results == []
    assert report.attribution_verified is False
    assert report.attribution_error is not None
    assert report.attributed_transcript is None


def test_diarized_llm_failure_does_not_fall_back_to_regex():
    client = _diarized_fake_client(
        error=RuntimeError("simulated API failure")
    )

    report = analyze_diarized_transcript(
        _diarized_segments(),
        use_llm=True,
        llm_client=client,
    )

    assert report.status == "REVIEW"
    assert report.score is None
    assert report.results == []
    assert report.attribution_verified is False
    assert report.llm_error is not None
    assert "simulated API failure" in report.llm_error


def test_diarized_analysis_requires_llm_for_role_attribution():
    report = analyze_diarized_transcript(
        _diarized_segments(),
        use_llm=False,
    )

    assert report.status == "REVIEW"
    assert report.score is None
    assert report.results == []
    assert report.attribution_verified is False
    assert "LLM disabled" in report.attribution_error