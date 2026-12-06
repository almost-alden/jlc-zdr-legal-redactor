"""Unit tests for Mother-May-I gate enforcement, PDF scrubbing, and hash-chained audit logs."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import pytest

from src.detectors.deterministic import DeterministicDetector
from src.detectors.local_llm import LocalLLMDetector, compute_prompt_sha256
from src.gate import (
    MotherMayIGate,
    UnapprovedSpansError,
    merge_detections,
    verify_audit_log_chain,
)
from src.ingest import ingest_document
from src.models import (
    DetectedSpan,
    DetectionSource,
    EntityCategory,
    ReviewStatus,
    ReviewerDecision,
    RiskLevel,
)


def test_merge_detections_promotes_hybrid_and_preserves_enclosing_clause() -> None:
    det = [
        DetectedSpan(
            span_id="d1",
            category=EntityCategory.DEAL_DOLLAR_AMOUNT,
            text="$24,000,000",
            start=80,
            end=91,
            page=1,
            line=3,
            confidence=0.86,
            source=DetectionSource.DETERMINISTIC,
            risk_level=RiskLevel.HIGH,
            detector_rule="regex_deal_dollar_amount",
            rationale="Monetary figure.",
        )
    ]
    llm = [
        DetectedSpan(
            span_id="l1",
            category=EntityCategory.PRIVILEGE_MARKER,
            text="Litigation Reserve Assessment: Worst-case exposure at $24,000,000.",
            start=26,
            end=92,
            page=1,
            line=3,
            confidence=0.83,
            source=DetectionSource.LOCAL_LLM,
            risk_level=RiskLevel.CRITICAL,
            detector_rule="local_llm:mock",
            rationale="Reserve assessment.",
        )
    ]
    merged = merge_detections(det, llm)
    assert len(merged) == 1
    assert merged[0].category == EntityCategory.PRIVILEGE_MARKER
    assert merged[0].source == DetectionSource.HYBRID
    assert merged[0].start == 26
    assert merged[0].end == 92


def test_mother_may_i_blocks_unapproved_and_respects_rejections(
    sample_txt_file: Path, tmp_path: Path
) -> None:
    doc = ingest_document(sample_txt_file)
    det_spans = DeterministicDetector(use_presidio=False).detect(doc)
    llm_spans, llm_meta = LocalLLMDetector().detect(doc)
    merged = merge_detections(det_spans, llm_spans)

    gate = MotherMayIGate()
    queue = gate.stage_for_review(
        doc=doc,
        spans=merged,
        model_fingerprint=llm_meta["model_fingerprint"],
        prompt_sha256=compute_prompt_sha256(),
        zdr_strict_mode=True,
        queue_output_path=tmp_path / "queue.json",
    )

    # SSN & Email auto-staged; Client Identity, Privilege Marker, Deal Dollar require human review
    statuses_by_cat = {item.span.category: item.status for item in queue.items}
    assert statuses_by_cat[EntityCategory.SSN] == ReviewStatus.AUTO_STAGED
    assert statuses_by_cat[EntityCategory.EMAIL] == ReviewStatus.AUTO_STAGED
    assert statuses_by_cat[EntityCategory.CLIENT_IDENTITY] == ReviewStatus.PENDING_REVIEW
    assert statuses_by_cat[EntityCategory.PRIVILEGE_MARKER] == ReviewStatus.PENDING_REVIEW
    assert statuses_by_cat[EntityCategory.DEAL_DOLLAR_AMOUNT] == ReviewStatus.PENDING_REVIEW

    audit_log = tmp_path / "audit_log.jsonl"
    out_dir = tmp_path / "out"

    # Must block before human decisions
    with pytest.raises(UnapprovedSpansError) as exc_info:
        gate.finalize(doc, queue, out_dir, audit_log)
    assert len(exc_info.value.pending_span_ids) >= 3

    # Approve all pending except reject MATTER_ID to test selective rejection
    decisions: list[ReviewerDecision] = []
    for item in queue.items:
        if item.status == ReviewStatus.PENDING_REVIEW:
            action = "reject" if item.span.category == EntityCategory.MATTER_ID else "approve"
            decisions.append(
                ReviewerDecision(
                    span_id=item.span.span_id,
                    action=action,  # type: ignore[arg-type]
                    reviewer_id="partner_jlc",
                    comment="Verified during unit test.",
                )
            )
    gate.apply_decisions(queue, decisions)
    res = gate.finalize(doc, queue, out_dir, audit_log)

    redacted_md = Path(res.redacted_markdown_path).read_text(encoding="utf-8")
    assert "901-00-1234" not in redacted_md
    assert "legal@horizon-synth.example" not in redacted_md
    assert "Horizon Capital Partners" not in redacted_md
    assert "$2,500,000" not in redacted_md
    assert "[REDACTED:SSN]" in redacted_md
    # Rejected matter ID remains intact
    assert "MTR-2026-1010" in redacted_md


def test_physical_pdf_scrubbing_and_tamper_evident_audit_chain(
    sample_pdf_file: Path, sample_txt_file: Path, tmp_path: Path
) -> None:
    gate = MotherMayIGate()
    det = DeterministicDetector(use_presidio=False)
    llm = LocalLLMDetector()
    audit_log = tmp_path / "audit_log.jsonl"
    out_dir = tmp_path / "out"

    # Process PDF first
    pdf_doc = ingest_document(sample_pdf_file)
    pdf_spans = merge_detections(det.detect(pdf_doc), llm.detect(pdf_doc)[0])
    pdf_queue = gate.stage_for_review(
        pdf_doc, pdf_spans, llm.backend.model_fingerprint, llm.prompt_sha256, True
    )
    gate.approve_all_pending(pdf_queue, reviewer_id="gc_reviewer")
    pdf_res = gate.finalize(pdf_doc, pdf_queue, out_dir, audit_log)

    assert pdf_res.redacted_pdf_path is not None
    redacted_pdf_path = Path(pdf_res.redacted_pdf_path)
    assert redacted_pdf_path.exists()

    # Re-ingest redacted PDF and prove underlying sensitive text bytes are physically scrubbed
    with pymupdf.open(str(redacted_pdf_path)) as scrubbed:
        scrubbed_text = "\n".join(page.get_text() for page in scrubbed)
    assert "902-00-5678" not in scrubbed_text
    assert "ATTORNEY-CLIENT PRIVILEGED" not in scrubbed_text
    assert "Summit Logistics LLC" not in scrubbed_text
    assert "$15,000,000" not in scrubbed_text
    assert "notice@summit-synth.example" not in scrubbed_text

    # Append a second document to audit log to test hash-chain continuity
    txt_doc = ingest_document(sample_txt_file)
    txt_spans = merge_detections(det.detect(txt_doc), llm.detect(txt_doc)[0])
    txt_queue = gate.stage_for_review(
        txt_doc, txt_spans, llm.backend.model_fingerprint, llm.prompt_sha256, True
    )
    gate.approve_all_pending(txt_queue, reviewer_id="gc_reviewer")
    gate.finalize(txt_doc, txt_queue, out_dir, audit_log)

    # Zero raw PII strings may appear inside audit_log.jsonl
    raw_audit = audit_log.read_text(encoding="utf-8")
    assert "902-00-5678" not in raw_audit
    assert "901-00-1234" not in raw_audit
    assert "notice@summit-synth.example" not in raw_audit

    ok, errors = verify_audit_log_chain(audit_log)
    assert ok is True
    assert errors == []

    # Tamper with one character in the first log entry and assert detection
    lines = audit_log.read_text(encoding="utf-8").splitlines()
    entry0 = json.loads(lines[0])
    entry0["source_filename"] = "tampered_filename.pdf"
    lines[0] = json.dumps(entry0)
    audit_log.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tampered_ok, tampered_errors = verify_audit_log_chain(audit_log)
    assert tampered_ok is False
    assert len(tampered_errors) >= 1
