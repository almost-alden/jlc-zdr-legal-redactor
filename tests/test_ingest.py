"""Unit tests for PDF, DOCX, and TXT/Markdown ingestion and offset preservation."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from src.ingest import compute_file_sha256, extract_context_snippet, ingest_document, locate_span


def test_ingest_txt_preserves_pages_and_exact_offsets(sample_txt_file: Path) -> None:
    doc = ingest_document(sample_txt_file)
    assert doc.source_format == "txt"
    assert doc.page_count == 2
    assert len(doc.lines) >= 6
    for line in doc.lines:
        assert doc.full_text[line.char_start : line.char_end] == line.text

    target = "901-00-1234"
    start = doc.full_text.index(target)
    page, line_no = locate_span(doc, start, start + len(target))
    assert page == 1
    assert line_no == 4

    target_p2 = "$2,500,000"
    start_p2 = doc.full_text.index(target_p2)
    page2, _ = locate_span(doc, start_p2, start_p2 + len(target_p2))
    assert page2 == 2


def test_ingest_pdf_preserves_bboxes_and_sha256(sample_pdf_file: Path) -> None:
    doc = ingest_document(sample_pdf_file)
    assert doc.source_format == "pdf"
    assert doc.extractor_used == "pymupdf"
    assert doc.page_count == 2
    assert doc.doc_sha256 == compute_file_sha256(sample_pdf_file)
    assert all(line.bbox is not None for line in doc.lines)
    for line in doc.lines:
        assert doc.full_text[line.char_start : line.char_end] == line.text


def test_ingest_docx_extracts_paragraphs_tables_and_page_breaks(sample_docx_file: Path) -> None:
    doc = ingest_document(sample_docx_file)
    assert doc.source_format == "docx"
    assert doc.extractor_used == "python-docx"
    assert doc.page_count == 2
    assert "Beacon BioSciences" in doc.full_text
    assert "EIN: 88-1234567" in doc.full_text
    for line in doc.lines:
        assert doc.full_text[line.char_start : line.char_end] == line.text

    idx_ocg = doc.full_text.index("OCG Exception:")
    page, _ = locate_span(doc, idx_ocg, idx_ocg + 12)
    assert page == 2


def test_ingest_docling_fallback_when_pdf_has_no_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blank_pdf = tmp_path / "scanned_empty.pdf"
    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(str(blank_pdf))
    pdf.close()

    monkeypatch.setattr(
        "src.ingest._try_docling_extract",
        lambda _path: "OCR Recovered Line\nGuarantor SSN: 900-00-9999",
    )
    doc = ingest_document(blank_pdf)
    assert doc.extractor_used == "docling_fallback"
    assert "900-00-9999" in doc.full_text


def test_ingest_errors_and_context_snippet(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ingest_document(tmp_path / "missing.pdf")

    bad_file = tmp_path / "archive.zip"
    bad_file.write_bytes(b"PK\x03\x04")
    with pytest.raises(ValueError):
        ingest_document(bad_file)

    snippet = extract_context_snippet("A" * 60 + "TARGET" + "B" * 60, 60, 66, window=10)
    assert snippet.startswith("...")
    assert snippet.endswith("...")
    assert "TARGET" in snippet
