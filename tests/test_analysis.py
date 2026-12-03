"""
test_analysis.py

Tests for the combined analysis (compliance + tone) and its JSON contract,
using a FAKE client so they run offline and deterministically.
"""

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detection.rules import ALL_RULES
from src.detection.tone import DIMENSIONS
from src.ingestion.pipeline import IngestionError
import src.scoring.analysis as analysis_module
from src.scoring.analysis import analyze_call, analyze_folder, main, summarize
from src.detection.tone import ToneReport

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"
CLEAN = SAMPLE_DIR / "call_001_compliant.txt"
BAD = SAMPLE_DIR / "call_002_noncompliant.txt"
CLEAN_QUOTE = "this call may be recorded for quality assurance purposes"


def compliance_reply():
    results = {r.rule_id: {"satisfied": True, "evidence": None} for r in ALL_RULES}
    return json.dumps({"results": results})


def tone_reply(**overrides):
    body = {d: {"score": 4, "evidence": CLEAN_QUOTE} for d in DIMENSIONS}
    for dim, (score, evidence) in overrides.items():
        body[dim] = {"score": score, "evidence": evidence}
    return json.dumps({"ratings": body})


def routing_client(tone_content=None, error=None):
    """Answers the compliance request and the tone request differently, like the real API."""

    class Completions:
        calls = 0

        def create(self, **kwargs):
            Completions.calls += 1
            if error:
                raise error
            user = kwargs["messages"][1]["content"]
            content = compliance_reply() if user.startswith("RULES:") else (tone_content or tone_reply())
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    return SimpleNamespace(chat=SimpleNamespace(completions=Completions())), Completions


def test_clean_call_produces_the_full_contract():
    client, _ = routing_client()
    r = analyze_call(CLEAN, llm_client=client)
    assert r["schema_version"] == 1
    assert r["call_id"] == "call_001_compliant"
    assert r["source_file"].endswith("call_001_compliant.txt") and "\\" not in r["source_file"]
    assert r["compliance"]["status"] == "PASS" and r["compliance"]["engine"] == "hybrid"
    assert r["tone"]["available"] and r["tone"]["flag"] == "OK"
    assert len(r["compliance"]["rules"]) == len(ALL_RULES)
    assert {x["dimension"] for x in r["tone"]["ratings"]} == set(DIMENSIONS)
    assert r["needs_review"] is False and r["review_reasons"] == []
    assert "Agent:" in r["transcript"]
    assert r["analyzed_at"].endswith("+00:00")
    json.dumps(r)  # must be JSON-serializable


def test_bad_call_and_low_tone_both_appear_as_review_reasons():
    bad_quote = "You need to pay this today or we're going to escalate this"
    client, _ = routing_client(tone_content=tone_reply(professionalism=(2, bad_quote)))
    r = analyze_call(BAD, llm_client=client)
    assert r["compliance"]["status"] == "FAIL"
    assert r["tone"]["flag"] == "REVIEW"
    assert r["needs_review"] is True
    assert r["review_reasons"] == ["compliance FAIL", "tone REVIEW"]


def test_no_llm_mode_uses_regex_only_and_makes_no_requests():
    client, completions = routing_client()
    r = analyze_call(CLEAN, use_llm=False, llm_client=client)
    assert completions.calls == 0
    assert r["compliance"]["engine"] == "regex"
    assert r["tone"]["available"] is False and r["tone"]["score"] is None
    assert r["compliance"]["status"] == "PASS" and r["needs_review"] is False
    json.dumps(r)


def test_unattributed_transcript_has_no_compliance_or_combined_score(tmp_path):
    transcript_file = tmp_path / "unattributed_call.txt"
    transcript_file.write_text(
        "This call may be recorded.\n"
        "You better pay or you will be arrested.",
        encoding="utf-8",
    )

    result = analyze_call(transcript_file, use_llm=False)

    assert result["compliance"]["status"] == "REVIEW"
    assert result["compliance"]["score"] is None
    assert result["compliance"]["attribution_verified"] is False
    assert result["compliance"]["attribution_error"] is not None

    assert result["tone"]["available"] is False
    assert result["combined_score"] is None

    assert result["needs_review"] is True
    assert "compliance REVIEW" in result["review_reasons"]

    json.dumps(result)


def test_transcript_can_be_left_out():
    r = analyze_call(CLEAN, use_llm=False, include_transcript=False)
    assert r["transcript"] is None


def test_api_outage_still_returns_a_result_and_unavailable_tone_does_not_flag():
    client, _ = routing_client(error=RuntimeError("rate limited"))
    r = analyze_call(CLEAN, llm_client=client)
    assert r["compliance"]["engine"] == "regex (LLM unavailable)"
    assert "rate limited" in r["compliance"]["llm_error"]
    assert r["tone"]["available"] is False
    assert r["needs_review"] is False  # outage alone is not a reason to flag a call


def test_unreadable_single_file_raises():
    with pytest.raises(IngestionError):
        analyze_call(SAMPLE_DIR / "nope.txt", use_llm=False)


def test_folder_batch_keeps_going_past_a_bad_file(tmp_path):
    shutil.copy(CLEAN, tmp_path / "a_clean.txt")
    shutil.copy(BAD, tmp_path / "b_bad.txt")
    (tmp_path / "c_empty.txt").write_text("")
    (tmp_path / "ignore_me.pdf").write_text("not a call")
    results = analyze_folder(tmp_path, use_llm=False)
    assert [r["call_id"] for r in results] == ["a_clean", "b_bad", "c_empty"]
    assert "error" in results[2] and "empty" in results[2]["error"]
    assert results[2]["schema_version"] == 1
    json.dumps(results)


def test_summarize_counts_statuses_errors_and_reviews(tmp_path):
    shutil.copy(CLEAN, tmp_path / "a_clean.txt")
    shutil.copy(BAD, tmp_path / "b_bad.txt")
    (tmp_path / "c_empty.txt").write_text("")
    s = summarize(analyze_folder(tmp_path, use_llm=False))
    assert s["total"] == 3 and s["analyzed"] == 2 and s["errors"] == 1
    assert s["by_status"] == {"PASS": 1, "REVIEW": 0, "FAIL": 1}
    assert s["needs_review"] == 1


def test_folder_that_does_not_exist_raises(tmp_path):
    with pytest.raises(NotADirectoryError):
        analyze_folder(tmp_path / "missing")


def test_cli_writes_json_and_prints_summary(tmp_path, capsys):
    shutil.copy(CLEAN, tmp_path / "a_clean.txt")
    shutil.copy(BAD, tmp_path / "b_bad.txt")
    out = tmp_path / "results.json"
    code = main([str(tmp_path), "--no-llm", "--out", str(out)])
    printed = capsys.readouterr().out
    assert code == 0
    assert "2/2 analyzed" in printed and "1 need review" in printed
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert [r["call_id"] for r in saved] == ["a_clean", "b_bad"]


def test_cli_reports_unreadable_single_file(capsys):
    assert main([str(SAMPLE_DIR / "nope.txt"), "--no-llm"]) == 1
    assert "Could not analyze" in capsys.readouterr().out



# ---------- diarized audio integration ----------

def _fake_diarized_ingestion(tmp_path):
    audio_path = tmp_path / "diarized_call.wav"
    audio_path.write_bytes(b"mock audio")

    original_transcript = (
        "Speaker 1: I'm a debt collector.\n"
        "Speaker 2: I'm the account holder."
    )

    attributed_transcript = (
        "Agent: I'm a debt collector.\n"
        "Customer: I'm the account holder."
    )

    ingested = SimpleNamespace(
        text=original_transcript,
        source_file=str(audio_path),
        diarized=True,
        segments=[
            {
                "speaker": "Speaker 1",
                "text": "I'm a debt collector.",
            },
            {
                "speaker": "Speaker 2",
                "text": "I'm the account holder.",
            },
        ],
    )

    return audio_path, ingested, original_transcript, attributed_transcript


def test_diarized_audio_sends_attributed_transcript_to_tone(
    tmp_path, monkeypatch
):
    audio_path, ingested, _, attributed_transcript = (
        _fake_diarized_ingestion(tmp_path)
    )

    monkeypatch.setattr(
        analysis_module,
        "ingest_call",
        lambda path: ingested,
    )

    fake_compliance = SimpleNamespace(
        status="PASS",
        score=100,
        engine="hybrid",
        llm_error=None,
        attribution_verified=True,
        attribution_error=None,
        results=[],
        attributed_transcript=attributed_transcript,
    )

    compliance_calls = []

    def fake_diarized_analysis(*args, **kwargs):
        compliance_calls.append((args, kwargs))
        return fake_compliance

    tone_calls = []

    def fake_tone_analysis(transcript, client=None):
        tone_calls.append(transcript)
        return ToneReport(available=False, error="Mock tone result")

    monkeypatch.setattr(
        analysis_module,
        "analyze_diarized_transcript",
        fake_diarized_analysis,
    )
    monkeypatch.setattr(
        analysis_module,
        "analyze_tone",
        fake_tone_analysis,
    )

    result = analyze_call(audio_path, use_llm=True)

    assert len(compliance_calls) == 1
    assert len(tone_calls) == 1

    # Tone receives verified Agent/Customer labels, never neutral labels.
    assert tone_calls[0] == attributed_transcript
    assert "Agent:" in tone_calls[0]
    assert "Customer:" in tone_calls[0]
    assert "Speaker 1:" not in tone_calls[0]

    # The dashboard/API transcript uses the attributed version too.
    assert result["transcript"] == attributed_transcript
    assert result["compliance"]["attribution_verified"] is True


def test_unverified_diarized_audio_skips_tone_and_preserves_original_transcript(
    tmp_path, monkeypatch
):
    audio_path, ingested, original_transcript, _ = (
        _fake_diarized_ingestion(tmp_path)
    )

    monkeypatch.setattr(
        analysis_module,
        "ingest_call",
        lambda path: ingested,
    )

    fake_compliance = SimpleNamespace(
        status="REVIEW",
        score=None,
        engine="hybrid (attribution unverified)",
        llm_error=None,
        attribution_verified=False,
        attribution_error="Agent could not be verified.",
        results=[],
        attributed_transcript=None,
    )

    monkeypatch.setattr(
        analysis_module,
        "analyze_diarized_transcript",
        lambda *args, **kwargs: fake_compliance,
    )

    def unexpected_tone_call(*args, **kwargs):
        pytest.fail("Tone analysis must not run without verified Agent attribution.")

    monkeypatch.setattr(
        analysis_module,
        "analyze_tone",
        unexpected_tone_call,
    )

    result = analyze_call(audio_path, use_llm=True)

    assert result["compliance"]["status"] == "REVIEW"
    assert result["compliance"]["score"] is None
    assert result["compliance"]["attribution_verified"] is False

    assert result["tone"]["available"] is False
    assert "attribution" in result["tone"]["error"].lower()

    assert result["combined_score"] is None
    assert result["needs_review"] is True
    assert result["transcript"] == original_transcript


def test_diarized_audio_no_llm_skips_tone_and_role_attribution(
    tmp_path, monkeypatch
):
    audio_path, ingested, original_transcript, _ = (
        _fake_diarized_ingestion(tmp_path)
    )

    monkeypatch.setattr(
        analysis_module,
        "ingest_call",
        lambda path: ingested,
    )

    def fake_diarized_analysis(*args, **kwargs):
        assert kwargs["use_llm"] is False

        return SimpleNamespace(
            status="REVIEW",
            score=None,
            engine="regex (speaker attribution unavailable)",
            llm_error=None,
            attribution_verified=False,
            attribution_error="LLM disabled.",
            results=[],
            attributed_transcript=None,
        )

    monkeypatch.setattr(
        analysis_module,
        "analyze_diarized_transcript",
        fake_diarized_analysis,
    )

    def unexpected_tone_call(*args, **kwargs):
        pytest.fail("Tone analysis must remain disabled in no-LLM mode.")

    monkeypatch.setattr(
        analysis_module,
        "analyze_tone",
        unexpected_tone_call,
    )

    result = analyze_call(audio_path, use_llm=False)

    assert result["compliance"]["status"] == "REVIEW"
    assert result["compliance"]["score"] is None
    assert result["tone"]["available"] is False
    assert result["combined_score"] is None
    assert result["transcript"] == original_transcript
