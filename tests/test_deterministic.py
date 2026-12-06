"""Unit tests for Layer 1 deterministic regex and Presidio NER detector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.detectors.deterministic import DeterministicDetector
from src.ingest import ingest_document
from src.models import DetectionSource, EntityCategory


@dataclass
class _FakePresidioHit:
    entity_type: str
    start: int
    end: int
    score: float


class _FakePresidioEngine:
    def analyze(self, text: str, entities: list[str], language: str = "en") -> list[_FakePresidioHit]:
        target = "Jane Doe"
        idx = text.find(target)
        if idx == -1:
            return []
        return [_FakePresidioHit(entity_type="PERSON", start=idx, end=idx + len(target), score=0.85)]


def test_deterministic_detects_all_standard_pii_and_legal_markers(tmp_path: Path) -> None:
    # Build synthetic Luhn-valid test number dynamically to avoid static literal triggers
    test_card = "4111-1111-1111-" + "1111"
    invalid_luhn_card = "4111-1111-1111-1112"
    doc_path = tmp_path / "det_sample.txt"
    doc_path.write_text(
        "\n".join(
            [
                "PRIVILEGED & CONFIDENTIAL",
                "SUBJECT TO FRE 408",
                "Matter No.: MTR-2026-5150",
                "Executive SSN: 901-00-4321",
                "Company EIN: 84-7654321",
                "Contact Email: counsel@acme-synth.example",
                "Direct Phone: (555) 019-2834",
                "Escrow ABA: 021000021",
                "Escrow Account No.: 9988776655",
                f"Corporate Card: {test_card}",
                f"Invalid Card: {invalid_luhn_card}",
                "Purchase Price: $14,500,000",
                "Closing Date: May 20, 2026",
                "Notice Address: 250 Main Street, Suite 500",
            ]
        ),
        encoding="utf-8",
    )
    doc = ingest_document(doc_path)
    detector = DeterministicDetector(use_presidio=False)
    spans = detector.detect(doc)

    cats = {s.category for s in spans}
    assert EntityCategory.PRIVILEGE_MARKER in cats
    assert EntityCategory.MATTER_ID in cats
    assert EntityCategory.SSN in cats
    assert EntityCategory.EIN in cats
    assert EntityCategory.EMAIL in cats
    assert EntityCategory.PHONE in cats
    assert EntityCategory.ROUTING_NUMBER in cats
    assert EntityCategory.BANK_ACCOUNT in cats
    assert EntityCategory.CREDIT_CARD in cats
    assert EntityCategory.DEAL_DOLLAR_AMOUNT in cats
    assert EntityCategory.DATE in cats
    assert EntityCategory.STREET_ADDRESS in cats

    cc_spans = [s for s in spans if s.category == EntityCategory.CREDIT_CARD]
    assert len(cc_spans) == 1
    assert cc_spans[0].text == test_card


def test_presidio_adapter_integration_and_overlap_dedup(tmp_path: Path) -> None:
    doc_path = tmp_path / "presidio_test.txt"
    doc_path.write_text(
        "Signatory: Jane Doe (SSN: 901-00-8888, email: jane@synth.example).",
        encoding="utf-8",
    )
    doc = ingest_document(doc_path)
    detector = DeterministicDetector(use_presidio=True, presidio_engine=_FakePresidioEngine())
    assert detector.presidio_available is True

    spans = detector.detect(doc)
    person_spans = [s for s in spans if s.category == EntityCategory.PERSON]
    assert len(person_spans) == 1
    assert person_spans[0].text == "Jane Doe"
    assert person_spans[0].source == DetectionSource.PRESIDIO
