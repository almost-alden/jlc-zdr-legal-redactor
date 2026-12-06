"""Document ingestion layer for PDF, DOCX, and TXT/Markdown with page/line offset tracking."""

from __future__ import annotations

import hashlib
import re
from bisect import bisect_right
from pathlib import Path
from typing import Any

import docx
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
import pymupdf

from src.models import IngestedDocument, LineOffset, PageSpan

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def compute_file_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file using streaming reads."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _try_docling_extract(path: Path) -> str | None:
    """Attempt optional Docling extraction when available (e.g., scanned/complex PDFs)."""
    try:
        from docling.document_converter import DocumentConverter  # type: ignore[import-not-found]
    except ImportError:
        return None

    try:
        converter = DocumentConverter()
        result = converter.convert(str(path))
        exported = result.document.export_to_markdown()
        return exported if exported and exported.strip() else None
    except Exception:
        return None


def _build_offsets_from_page_lines(
    page_line_records: list[tuple[int, str, tuple[float, float, float, float] | None]],
    total_pages: int,
) -> tuple[str, list[PageSpan], list[LineOffset]]:
    """Assemble full_text, PageSpan, and LineOffset lists with guaranteed exact slicing."""
    parts: list[str] = []
    lines: list[LineOffset] = []
    page_bounds: dict[int, list[int]] = {}
    cursor = 0
    prev_page: int | None = None

    for line_idx, (page_num, raw_line, bbox) in enumerate(page_line_records, start=1):
        clean_line = raw_line.rstrip("\r\n")
        if prev_page is not None:
            sep = "\n\n" if page_num != prev_page else "\n"
            parts.append(sep)
            cursor += len(sep)
        char_start = cursor
        parts.append(clean_line)
        cursor += len(clean_line)
        char_end = cursor

        lines.append(
            LineOffset(
                page_number=page_num,
                line_number=line_idx,
                char_start=char_start,
                char_end=char_end,
                text=clean_line,
                bbox=bbox,
            )
        )
        if page_num not in page_bounds:
            page_bounds[page_num] = [char_start, char_end]
        else:
            page_bounds[page_num][1] = char_end
        prev_page = page_num

    full_text = "".join(parts)
    pages: list[PageSpan] = []
    last_end = 0
    for p in range(1, max(1, total_pages) + 1):
        if p in page_bounds:
            start, end = page_bounds[p]
            pages.append(PageSpan(page_number=p, char_start=start, char_end=end))
            last_end = end
        else:
            pages.append(PageSpan(page_number=p, char_start=last_end, char_end=last_end))

    return full_text, pages, lines


def _extract_pdf_records(
    path: Path,
) -> tuple[list[tuple[int, str, tuple[float, float, float, float] | None]], int, dict[str, Any]]:
    """Extract lines and bounding boxes per page from a PDF via PyMuPDF."""
    records: list[tuple[int, str, tuple[float, float, float, float] | None]] = []
    meta: dict[str, Any] = {}
    with pymupdf.open(str(path)) as pdf_doc:
        total_pages = max(1, len(pdf_doc))
        meta = {k: str(v) for k, v in (pdf_doc.metadata or {}).items() if v}
        for page_index, page in enumerate(pdf_doc):
            page_num = page_index + 1
            page_dict = page.get_text("dict")
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    line_text = "".join(span.get("text", "") for span in line.get("spans", []))
                    if not line_text.strip():
                        continue
                    bbox_raw = line.get("bbox")
                    bbox: tuple[float, float, float, float] | None = None
                    if bbox_raw and len(bbox_raw) == 4:
                        bbox = (
                            float(bbox_raw[0]),
                            float(bbox_raw[1]),
                            float(bbox_raw[2]),
                            float(bbox_raw[3]),
                        )
                    records.append((page_num, line_text, bbox))
    return records, total_pages, meta


def _paragraph_has_page_break(paragraph: Paragraph) -> bool:
    """Return True if a DOCX paragraph contains an explicit page break element."""
    for br in paragraph._element.findall(f".//{_W_NS}br"):
        if br.get(f"{_W_NS}type") == "page":
            return True
    return False


def _extract_docx_records(
    path: Path,
) -> tuple[list[tuple[int, str, tuple[float, float, float, float] | None]], int]:
    """Extract ordered paragraphs and table rows from a DOCX document."""
    word_doc = docx.Document(str(path))
    records: list[tuple[int, str, tuple[float, float, float, float] | None]] = []
    current_page = 1

    for child in word_doc.element.body:
        if isinstance(child, CT_P):
            para = Paragraph(child, word_doc)
            has_break = _paragraph_has_page_break(para)
            text = para.text
            if text.strip():
                for sub_line in text.splitlines():
                    if sub_line.strip():
                        records.append((current_page, sub_line, None))
            if has_break:
                current_page += 1
        elif isinstance(child, CT_Tbl):
            table = Table(child, word_doc)
            for row in table.rows:
                row_cells = [
                    " ".join(cell.text.split()) for cell in row.cells if cell.text.strip()
                ]
                # Deduplicate adjacent merged-cell duplicates while preserving order
                deduped: list[str] = []
                for cell_val in row_cells:
                    if not deduped or deduped[-1] != cell_val:
                        deduped.append(cell_val)
                row_line = " | ".join(deduped)
                if row_line.strip():
                    records.append((current_page, row_line, None))

    total_pages = max(1, max((r[0] for r in records), default=1))
    return records, total_pages


def _extract_txt_records(
    path: Path,
) -> tuple[list[tuple[int, str, tuple[float, float, float, float] | None]], int]:
    """Extract lines from plain text or markdown, splitting form-feeds into pages."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    raw_pages = raw.split("\f") if "\f" in raw else [raw]
    records: list[tuple[int, str, tuple[float, float, float, float] | None]] = []
    for page_num, page_text in enumerate(raw_pages, start=1):
        for line in page_text.splitlines():
            records.append((page_num, line, None))
    return records, max(1, len(raw_pages))


def ingest_document(path: str | Path, prefer_docling: bool = False) -> IngestedDocument:
    """Ingest a PDF, DOCX, or TXT/MD file and preserve exact page, line, and character offsets."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        source_format: str = "pdf"
    elif suffix == ".docx":
        source_format = "docx"
    elif suffix in {".txt", ".md"}:
        source_format = "txt"
    else:
        raise ValueError(f"Unsupported file format '{suffix}'. Expected .pdf, .docx, .txt, or .md.")

    doc_sha256 = compute_file_sha256(file_path)
    document_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", file_path.stem).strip("_") or doc_sha256[:12]

    metadata: dict[str, Any] = {
        "filename": file_path.name,
        "size_bytes": file_path.stat().st_size,
    }
    extractor_used = "unknown"

    if source_format == "pdf":
        records: list[tuple[int, str, tuple[float, float, float, float] | None]] = []
        total_pages = 1
        if prefer_docling:
            docling_text = _try_docling_extract(file_path)
            if docling_text:
                records = [(1, line, None) for line in docling_text.splitlines() if line.strip()]
                extractor_used = "docling"
        if not records:
            records, total_pages, pdf_meta = _extract_pdf_records(file_path)
            metadata.update(pdf_meta)
            extractor_used = "pymupdf"
            if not records:
                docling_text = _try_docling_extract(file_path)
                if docling_text:
                    records = [
                        (1, line, None) for line in docling_text.splitlines() if line.strip()
                    ]
                    extractor_used = "docling_fallback"
    elif source_format == "docx":
        records, total_pages = _extract_docx_records(file_path)
        extractor_used = "python-docx"
    else:
        records, total_pages = _extract_txt_records(file_path)
        extractor_used = "text"

    full_text, pages, lines = _build_offsets_from_page_lines(records, total_pages)

    return IngestedDocument(
        document_id=document_id,
        source_path=str(file_path.resolve()),
        source_format=source_format,  # type: ignore[arg-type]
        doc_sha256=doc_sha256,
        full_text=full_text,
        page_count=len(pages),
        pages=pages,
        lines=lines,
        extractor_used=extractor_used,
        metadata=metadata,
    )


def locate_span(doc: IngestedDocument, char_start: int, char_end: int) -> tuple[int, int]:
    """Return (page_number, line_number) corresponding to a character offset span."""
    if not doc.lines:
        return (1, 1)

    starts = [line.char_start for line in doc.lines]
    idx = bisect_right(starts, char_start) - 1
    if idx < 0:
        idx = 0
    line = doc.lines[idx]
    if char_start > line.char_end and idx + 1 < len(doc.lines):
        line = doc.lines[idx + 1]
    return (line.page_number, line.line_number)


def extract_context_snippet(full_text: str, start: int, end: int, window: int = 45) -> str:
    """Return a readable context snippet surrounding [start, end) without altering offsets."""
    left = max(0, start - window)
    right = min(len(full_text), end + window)
    snippet = full_text[left:right].replace("\n", " ")
    prefix = "..." if left > 0 else ""
    suffix = "..." if right < len(full_text) else ""
    return f"{prefix}{snippet}{suffix}"
