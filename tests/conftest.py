"""Shared pytest fixtures for CPU-runnable ZDR Legal Redactor tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import docx
import pymupdf
import pytest


@pytest.fixture()
def sample_txt_file(tmp_path: Path) -> Path:
    path = tmp_path / "sample_contract.txt"
    content = (
        "PRIVILEGED & CONFIDENTIAL\n"
        "Matter No.: MTR-2026-1010\n"
        "Client: Horizon Capital Partners\n"
        "Contact SSN: 901-00-1234\n"
        "\f"
        "Page Two Settlement Authority of $2,500,000.\n"
        "Email: legal@horizon-synth.example\n"
    )
    path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture()
def sample_pdf_file(tmp_path: Path) -> Path:
    path = tmp_path / "sample_memo.pdf"
    pdf = pymupdf.open()
    p1 = pdf.new_page()
    p1.insert_text((50, 72), "ATTORNEY-CLIENT PRIVILEGED & CONFIDENTIAL", fontsize=10)
    p1.insert_text((50, 92), "Guarantor SSN: 902-00-5678", fontsize=10)
    p1.insert_text((50, 112), "Counterparty: Summit Logistics LLC", fontsize=10)
    p2 = pdf.new_page()
    p2.insert_text((50, 72), "Page 2 Purchase Price of $15,000,000", fontsize=10)
    p2.insert_text((50, 92), "Notice Email: notice@summit-synth.example", fontsize=10)
    pdf.save(str(path))
    pdf.close()
    return path


@pytest.fixture()
def sample_docx_file(tmp_path: Path) -> Path:
    path = tmp_path / "sample_agreement.docx"
    doc = docx.Document()
    doc.add_paragraph("COMMON INTEREST PRIVILEGE")
    doc.add_paragraph("Matter ID: MTR-2026-2020")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Entity"
    table.cell(0, 1).text = "Beacon BioSciences"
    table.cell(1, 0).text = "Tax ID"
    table.cell(1, 1).text = "EIN: 88-1234567"
    doc.add_page_break()
    doc.add_paragraph("OCG Exception: Expert witness travel billed at actual cost.")
    doc.save(str(path))
    return path


@pytest.fixture()
def mock_corpus_data() -> tuple[Path, dict[str, Any]]:
    corpus_dir = Path(__file__).resolve().parents[1] / "data" / "mock_corpus"
    gt_path = corpus_dir / "ground_truth.json"
    if not gt_path.exists():
        pytest.skip("Mock corpus has not been generated yet.")
    return corpus_dir, json.loads(gt_path.read_text(encoding="utf-8"))
