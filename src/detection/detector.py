"""
detector.py

Compliance detection. Takes a transcript and checks it against the rule set in
rules.py, returning a structured ComplianceReport.

Two engines:
  - regex (default): fast, free, offline. Matches exact phrases.
  - hybrid (use_llm=True): regex plus an LLM judgment layer (llm_classifier.py).
    If the LLM is unavailable, it falls back to regex and says so in the report.

How hybrid combines the two:
  - Required rules: PASS if regex found the phrase OR the LLM found it in other
    words (and its quote checks out). Regex hits are exact text, so they stand.
  - Prohibited rules: if the LLM gave a usable answer, it decides (it can tell a
    polite question from a demand). Otherwise regex decides.

Usage:
    from src.detection.detector import analyze_file
    report = analyze_file("data/sample/call_002_noncompliant.txt", use_llm=True)

CLI:
    python -m src.detection.detector <file> [--llm]
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from src.detection.llm_classifier import (
    LLMClassificationError,
    classify_with_llm,
    classify_diarized_with_llm,
)
from src.detection.rules import ALL_RULES, Rule

SEVERITY_WEIGHTS = {"high": 3, "medium": 2, "low": 1}


@dataclass
class RuleResult:
    rule_id: str
    name: str
    rule_type: str
    severity: str
    passed: bool
    evidence: str | None = None  # the matched text (found phrase or violation)
    source: str = "regex"  # which engine decided: "regex" or "llm"


@dataclass
class ComplianceReport:
    source_file: str
    results: list[RuleResult] = field(default_factory=list)
    engine: str = "regex"
    llm_error: str | None = None
    attribution_verified: bool = True
    attribution_error: str | None = None
    attributed_transcript: str | None = None

    @property
    def failures(self) -> list[RuleResult]:
        return [r for r in self.results if not r.passed]

    @property
    def score(self) -> int | None:
        """Severity-weighted percentage, or None when Agent speech is unverified."""
        if not self.attribution_verified:
            return None

        total = sum(SEVERITY_WEIGHTS[r.severity] for r in self.results)
        if total == 0:
            return 100

        earned = sum(
            SEVERITY_WEIGHTS[r.severity]
            for r in self.results
            if r.passed
        )
        return round(100 * earned / total)

    @property
    def status(self) -> str:
        """Return REVIEW when Agent speech cannot be verified."""
        if not self.attribution_verified:
            return "REVIEW"

        if not self.failures:
            return "PASS"

        if any(r.severity == "high" for r in self.failures):
            return "FAIL"

        return "REVIEW"



def extract_agent_text(transcript: str) -> str:
    """
    Return only explicitly labelled Agent speech.

    Never fall back to the full transcript: unlabelled or neutral speaker
    speech cannot safely be attributed to the Agent.
    """
    transcript = transcript.lstrip("\ufeff")

    agent_lines = [
        line.split(":", 1)[1].strip()
        for line in transcript.splitlines()
        if line.strip().lower().startswith("agent:")
    ]

    return " ".join(line for line in agent_lines if line)



def _first_match(rule: Rule, text: str) -> str | None:
    for pattern in rule.patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(0)
    return None


def _apply_rule_results(
    report: ComplianceReport,
    agent_text: str,
    verdicts: dict,
) -> None:
    """Apply existing regex and LLM verdict-combination rules to Agent speech."""
    for rule in ALL_RULES:
        matched = _first_match(rule, agent_text)
        verdict = verdicts.get(rule.rule_id)
        source = "regex"

        if rule.rule_type == "required":
            passed = matched is not None
            evidence = matched

            if not passed and verdict and verdict.satisfied and verdict.grounded:
                passed, evidence, source = True, verdict.evidence, "llm"

        else:
            if verdict is not None and verdict.grounded:
                passed = verdict.satisfied
                evidence = None if passed else verdict.evidence
                source = "llm"
            else:
                passed = matched is None
                evidence = matched

        report.results.append(
            RuleResult(
                rule_id=rule.rule_id,
                name=rule.name,
                rule_type=rule.rule_type,
                severity=rule.severity,
                passed=passed,
                evidence=evidence,
                source=source,
            )
        )


def analyze_transcript(
    transcript: str,
    source_file: str = "",
    use_llm: bool = False,
    llm_client=None,
) -> ComplianceReport:
    """Check one transcript against every rule and return a ComplianceReport."""
    agent_text = extract_agent_text(transcript)
    report = ComplianceReport(source_file=source_file)

    if not agent_text.strip():
        report.attribution_verified = False
        report.attribution_error = (
            "No explicitly labelled Agent speech was found. "
            "Compliance cannot be assessed until speaker roles are verified."
        )
        return report

    verdicts = {}
    if use_llm:
        try:
            verdicts = classify_with_llm(agent_text, ALL_RULES, client=llm_client)
            report.engine = "hybrid"
        except LLMClassificationError as exc:
            report.engine = "regex (LLM unavailable)"
            report.llm_error = str(exc)

    _apply_rule_results(report, agent_text, verdicts)
    return report


def analyze_diarized_transcript(
    segments: list[dict],
    source_file: str = "",
    use_llm: bool = True,
    llm_client=None,
) -> ComplianceReport:
    """
    Attribute neutral diarized speakers and evaluate only verified Agent speech.

    Role attribution and compliance classification happen in one LLM request.
    If attribution cannot be verified, no compliance score is produced.
    """
    report = ComplianceReport(source_file=source_file)

    speaker_texts: dict[str, str] = {}

    for segment in segments or []:
        if not isinstance(segment, dict):
            continue

        speaker = segment.get("speaker")
        text = segment.get("text")

        if not isinstance(speaker, str) or not speaker.strip():
            continue

        if not isinstance(text, str) or not text.strip():
            continue

        speaker = speaker.strip()
        text = text.strip()

        if speaker not in speaker_texts:
            speaker_texts[speaker] = text
        else:
            speaker_texts[speaker] += " " + text

    if not speaker_texts:
        report.attribution_verified = False
        report.attribution_error = (
            "No usable diarized speaker segments were found. "
            "Manual review is required."
        )
        return report

    if not use_llm:
        report.engine = "regex (speaker attribution unavailable)"
        report.attribution_verified = False
        report.attribution_error = (
            "Speaker roles cannot be verified with the LLM disabled. "
            "Compliance cannot be assessed safely."
        )
        return report

    try:
        classification = classify_diarized_with_llm(
            speaker_texts,
            rules=ALL_RULES,
            client=llm_client,
        )
    except LLMClassificationError as exc:
        report.engine = "LLM unavailable (attribution unverified)"
        report.llm_error = str(exc)
        report.attribution_verified = False
        report.attribution_error = (
            "Speaker roles could not be verified because the "
            "classification request failed."
        )
        return report

    if not classification.attribution_verified:
        report.engine = "hybrid (attribution unverified)"
        report.attribution_verified = False
        report.attribution_error = classification.attribution_error
        return report

    report.engine = "hybrid"
    report.attribution_verified = True

    # Convert only verified roles. All other speakers remain neutral.
    role_labels = {
        classification.agent_speaker: "Agent",
    }

    if classification.customer_speaker:
        role_labels[classification.customer_speaker] = "Customer"

    # Preserve chronological order and keep one speaker per line.
    transcript_lines: list[str] = []
    current_speaker = None
    current_parts: list[str] = []

    for segment in segments:
        if not isinstance(segment, dict):
            continue

        speaker = segment.get("speaker")
        text = segment.get("text")

        if (
            not isinstance(speaker, str)
            or not isinstance(text, str)
            or not speaker.strip()
            or not text.strip()
        ):
            continue

        speaker = speaker.strip()
        text = text.strip()

        if current_speaker is not None and speaker != current_speaker:
            display_label = role_labels.get(current_speaker, current_speaker)
            transcript_lines.append(
                f"{display_label}: {' '.join(current_parts)}"
            )
            current_parts = []

        current_speaker = speaker
        current_parts.append(text)

    if current_speaker is not None and current_parts:
        display_label = role_labels.get(current_speaker, current_speaker)
        transcript_lines.append(
            f"{display_label}: {' '.join(current_parts)}"
        )

    report.attributed_transcript = "\n".join(transcript_lines)

    # Compliance verdicts were generated in the same request as attribution.
    # They are grounded against the verified Agent's words.
    _apply_rule_results(
        report,
        classification.agent_text,
        classification.verdicts,
    )

    return report


def analyze_file(
    file_path: str | Path, use_llm: bool = False, llm_client=None
) -> ComplianceReport:
    """Ingest a call file (Sprint 1 pipeline), then analyze its transcript."""
    from src.ingestion.pipeline import ingest_call

    result = ingest_call(file_path)
    return analyze_transcript(
        result.text, source_file=result.source_file, use_llm=use_llm, llm_client=llm_client
    )


def format_report(report: ComplianceReport) -> str:
    score_text = (
        f"{report.score}/100"
        if report.score is not None
        else "n/a"
    )

    lines = [
        f"File:   {report.source_file}",
        f"Engine: {report.engine}",
        f"Status: {report.status}   Score: {score_text}",
        "-" * 60,
    ]

    if report.attribution_error:
        lines.insert(2, f"Note:   {report.attribution_error}")

    if report.llm_error:
        lines.insert(2, f"Note:   {report.llm_error}")

    for r in report.results:
        mark = "OK  " if r.passed else "FAIL"

        if r.rule_type == "required":
            detail = f'said: "{r.evidence}"' if r.passed else "never said"
        else:
            detail = (
                "not detected"
                if r.passed
                else f'violation: "{r.evidence}"'
            )

        lines.append(
            f"[{mark}] {r.rule_id} {r.name} "
            f"({r.severity}) - {detail} [{r.source}]"
        )

    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    args = [a for a in sys.argv[1:] if a != "--llm"]
    if len(args) != 1:
        print("Usage: python -m src.detection.detector <path-to-call-file> [--llm]")
        raise SystemExit(1)
    print(format_report(analyze_file(args[0], use_llm="--llm" in sys.argv)))