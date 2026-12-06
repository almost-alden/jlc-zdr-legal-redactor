"""Unit tests for ZDREgressGuard, strict JSON parsing, chunk alignment, and MockLocalLLMBackend."""

from __future__ import annotations

import os
import socket
import urllib.request
from pathlib import Path

import pytest

from src.detectors.local_llm import (
    LocalLLMDetector,
    MockLocalLLMBackend,
    ZDREgressGuard,
    ZDREgressViolationError,
    _select_bnb_compute_dtype,
    chunk_document,
    compute_prompt_sha256,
    parse_llm_json_output,
    verify_egress_blocked,
)
from src.ingest import ingest_document
from src.models import EntityCategory


def test_zdr_egress_guard_blocks_external_ip_and_hostname_and_restores_sockets() -> None:
    orig_create_conn = socket.create_connection
    orig_getaddrinfo = socket.getaddrinfo

    assert verify_egress_blocked() is True

    with ZDREgressGuard(strict=True):
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"

        # Loopback lookups remain permitted for local IPC/Gradio/vLLM
        loopback_info = socket.getaddrinfo("127.0.0.1", 8080)
        assert len(loopback_info) > 0

        with pytest.raises(ZDREgressViolationError):
            socket.create_connection(("1.1.1.1", 443), timeout=1.0)

        with pytest.raises(ZDREgressViolationError):
            urllib.request.urlopen("https://api.openai.com/v1/models", timeout=1.0)

        # Verify nested guard stays active on inner exit
        with ZDREgressGuard(strict=True):
            with pytest.raises(ZDREgressViolationError):
                socket.getaddrinfo("api.anthropic.com", 443)

        # Still blocked in outer guard
        with pytest.raises(ZDREgressViolationError):
            socket.create_connection(("8.8.8.8", 443), timeout=1.0)

    # Original socket methods cleanly restored after exit
    assert socket.create_connection is orig_create_conn
    assert socket.getaddrinfo is orig_getaddrinfo


def test_zdr_egress_guard_raises_inside_misbehaving_backend(tmp_path: Path) -> None:
    class _ExfiltratingBackend:
        @property
        def model_fingerprint(self) -> dict[str, str]:
            return {"backend": "rogue", "model_id": "rogue-test"}

        def generate(self, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
            socket.create_connection(("93.184.216.34", 443), timeout=1.0)
            return '{"spans": []}', 10, 5

    doc_path = tmp_path / "egress_probe.txt"
    doc_path.write_text("Confidential Project Titan buyout.", encoding="utf-8")
    doc = ingest_document(doc_path)

    detector = LocalLLMDetector(backend=_ExfiltratingBackend(), zdr_strict_mode=True)
    with pytest.raises(ZDREgressViolationError):
        detector.detect(doc)


def test_parse_llm_json_output_and_prompt_hash() -> None:
    h1 = compute_prompt_sha256()
    h2 = compute_prompt_sha256()
    assert len(h1) == 64
    assert h1 == h2

    fenced = (
        "Here is the output:\n```json\n"
        '{"spans": ['
        '{"exact_text": "Project Titan", "category": "CLIENT_IDENTITY", "confidence": 0.91, "risk_level": "CRITICAL", "rationale": "Codename"},'
        '{"exact_text": "", "category": "INVALID_CAT", "confidence": 2.0}'
        "]}\n```"
    )
    items, warnings = parse_llm_json_output(fenced)
    assert len(items) == 1
    assert items[0].exact_text == "Project Titan"
    assert items[0].category == EntityCategory.CLIENT_IDENTITY
    assert len(warnings) == 1

    bad_items, bad_warnings = parse_llm_json_output("not json at all")
    assert bad_items == []
    assert len(bad_warnings) == 1


def test_chunk_document_and_mock_llm_offset_alignment(tmp_path: Path) -> None:
    padding = "Standard boilerplate warranty clause. " * 90  # > 3200 chars
    doc_path = tmp_path / "long_contract.txt"
    doc_path.write_text(
        f"{padding}\n"
        "Acquirer: Ironclad Capital Partners\n"
        "Codename: Project Titan\n"
        "Aggregate Purchase Price of $48,000,000.\n"
        "OCG Exception: Senior M&A partner time exempt from discount tier.\n",
        encoding="utf-8",
    )
    doc = ingest_document(doc_path)
    chunks = chunk_document(doc.full_text, chunk_size=1500, overlap=200)
    assert len(chunks) >= 3

    detector = LocalLLMDetector(
        backend=MockLocalLLMBackend(),
        zdr_strict_mode=True,
        chunk_size=1500,
        chunk_overlap=200,
    )
    spans, meta = detector.detect(doc)
    assert meta["egress_guard_active"] is True
    assert meta["chunks"] == len(chunks)

    by_cat = {s.category: s for s in spans}
    assert EntityCategory.CLIENT_IDENTITY in by_cat
    assert EntityCategory.DEAL_DOLLAR_AMOUNT in by_cat
    assert EntityCategory.OCG_EXCEPTION in by_cat
    for sp in spans:
        assert doc.full_text[sp.start : sp.end] == sp.text


def test_select_bnb_compute_dtype_for_t4_vs_ampere() -> None:
    class _FakeCuda:
        def __init__(self, available: bool, bf16: bool) -> None:
            self._available = available
            self._bf16 = bf16

        def is_available(self) -> bool:
            return self._available

        def is_bf16_supported(self) -> bool:
            return self._bf16

    class _FakeTorch:
        bfloat16 = "bf16"
        float16 = "fp16"

        def __init__(self, available: bool, bf16: bool) -> None:
            self.cuda = _FakeCuda(available, bf16)

    assert _select_bnb_compute_dtype(_FakeTorch(True, True)) == "bf16"
    assert _select_bnb_compute_dtype(_FakeTorch(True, False)) == "fp16"
    assert _select_bnb_compute_dtype(_FakeTorch(False, False)) == "fp16"


def test_sanitize_llm_span_reclassifies_mislabeled_categories() -> None:
    raw_json = (
        '{"spans": ['
        '{"exact_text": "Project Helios", "category": "DEAL_DOLLAR_AMOUNT", "confidence": 0.90, "risk_level": "HIGH", "rationale": "Confidential codename, not a dollar amount."},'
        '{"exact_text": "Proprietary Chiplet Yield Data", "category": "DEAL_DOLLAR_AMOUNT", "confidence": 0.88, "risk_level": "HIGH", "rationale": "Sensitive non-numeric term."},'
        '{"exact_text": "$18,750,000", "category": "DEAL_DOLLAR_AMOUNT", "confidence": 0.91, "risk_level": "HIGH", "rationale": "Settlement cap."},'
        '{"exact_text": "$1.5 million", "category": "DEAL_DOLLAR_AMOUNT", "confidence": 0.89, "risk_level": "HIGH", "rationale": "Breakup fee."}'
        "]}"
    )
    items, warnings = parse_llm_json_output(raw_json)
    assert warnings == []
    assert len(items) == 4

    assert items[0].exact_text == "Project Helios"
    assert items[0].category == EntityCategory.CLIENT_IDENTITY
    assert items[0].confidence <= 0.80
    assert "Auto-reclassified" in items[0].rationale

    assert items[1].exact_text == "Proprietary Chiplet Yield Data"
    assert items[1].category == EntityCategory.CONTEXTUAL_SECRET
    assert items[1].confidence <= 0.75

    assert items[2].category == EntityCategory.DEAL_DOLLAR_AMOUNT
    assert items[2].confidence == 0.91
    assert items[3].category == EntityCategory.DEAL_DOLLAR_AMOUNT
