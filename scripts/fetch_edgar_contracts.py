"""Pre-stage public SEC EDGAR Material Contracts (EX-10 / EX-2) for stress-testing.

Downloads public corporate material agreements from SEC EDGAR under fair-access
headers and pacing BEFORE enabling ZDR air-gap mode for local inference.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import textwrap
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urljoin

import pymupdf

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ingest import compute_file_sha256

DEFAULT_CIKS: tuple[str, ...] = (
    "0000789019",  # Microsoft Corp
    "0000320193",  # Apple Inc.
    "0001018724",  # Amazon.com, Inc.
    "0000019617",  # JPMorgan Chase & Co.
    "0001652044",  # Alphabet Inc.
    "0001045810",  # NVIDIA Corp
    "0000078003",  # Pfizer Inc.
    "0001108524",  # Salesforce, Inc.
    "0000796343",  # Adobe Inc.
    "0001373715",  # ServiceNow, Inc.
)

DEFAULT_USER_AGENT = "JLC-ZDR-Legal-Redactor-Benchmark contact@jlc-zdr-redactor.example"

HttpGetFn = Callable[[str, str], bytes]


class _IndexTableParser(HTMLParser):
    """Extract table rows and cell hyperlinks from an SEC EDGAR filing index HTML page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[dict[str, Any]]] = []
        self._in_tr = False
        self._in_cell = False
        self._current_row: list[dict[str, Any]] = []
        self._cell_text_parts: list[str] = []
        self._cell_hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        if tag_l == "tr":
            self._in_tr = True
            self._current_row = []
        elif tag_l in {"td", "th"} and self._in_tr:
            self._in_cell = True
            self._cell_text_parts = []
            self._cell_hrefs = []
        elif tag_l == "a" and self._in_cell:
            attr_map = dict(attrs)
            href = attr_map.get("href")
            if href:
                self._cell_hrefs.append(href)

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in {"td", "th"} and self._in_cell:
            self._in_cell = False
            text = " ".join("".join(self._cell_text_parts).split())
            self._current_row.append({"text": text, "hrefs": list(self._cell_hrefs)})
        elif tag_l == "tr" and self._in_tr:
            self._in_tr = False
            if self._current_row:
                self.rows.append(self._current_row)

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell_text_parts.append(data)


class _CleanTextHTMLParser(HTMLParser):
    """Convert SEC HTML exhibit markup into readable line-oriented legal prose."""

    _SKIP_TAGS = {"script", "style", "head", "title", "noscript"}
    _BLOCK_TAGS = {
        "p",
        "div",
        "br",
        "tr",
        "li",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "blockquote",
        "section",
        "article",
        "hr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        if tag_l in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if tag_l in self._BLOCK_TAGS:
            self._chunks.append("\n")
        elif tag_l in {"td", "th"}:
            self._chunks.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return
        if tag_l in self._BLOCK_TAGS:
            self._chunks.append("\n")
        elif tag_l in {"td", "th"}:
            self._chunks.append(" ")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = html.unescape("".join(self._chunks)).replace("\xa0", " ")
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        cleaned_lines: list[str] = []
        blank_run = 0
        for line in lines:
            if not line:
                blank_run += 1
                if blank_run <= 1 and cleaned_lines:
                    cleaned_lines.append("")
            else:
                blank_run = 0
                cleaned_lines.append(line)
        return "\n".join(cleaned_lines).strip()


def html_to_clean_text(raw_html: str) -> str:
    """Convert raw SEC EDGAR HTML into clean paragraph-preserved plain text."""
    parser = _CleanTextHTMLParser()
    parser.feed(raw_html)
    parser.close()
    return parser.get_text()


def _normalize_edgar_href(href: str, base_url: str) -> str:
    clean = href.strip()
    if clean.startswith("/ix?doc="):
        clean = clean[len("/ix?doc=") :]
    elif clean.startswith("https://www.sec.gov/ix?doc="):
        clean = clean[len("https://www.sec.gov/ix?doc=") :]
    return urljoin(base_url, clean)


def parse_filing_index_exhibits(
    index_html: str,
    base_url: str = "https://www.sec.gov",
    min_bytes: int = 15_000,
    max_bytes: int = 2_500_000,
) -> list[dict[str, Any]]:
    """Parse EX-10.* and EX-2.* material contract links from an EDGAR filing index HTML page."""
    parser = _IndexTableParser()
    parser.feed(index_html)
    parser.close()

    exhibits: list[dict[str, Any]] = []
    for row in parser.rows:
        if len(row) < 4:
            continue
        texts = [cell["text"] for cell in row]
        # Skip header row
        if texts[0].lower() == "seq" or "document" in texts[2].lower() and "type" in texts[3].lower():
            continue

        # Standard EDGAR columns: Seq | Description | Document | Type | Size
        description = texts[1] if len(texts) > 1 else ""
        doc_cell = row[2]
        exhibit_type = texts[3].strip().upper()
        size_text = texts[4].replace(",", "").strip() if len(texts) > 4 else ""

        if not (exhibit_type.startswith("EX-10") or exhibit_type.startswith("EX-2")):
            continue
        if not doc_cell["hrefs"]:
            continue

        size_bytes: int | None = None
        if size_text.isdigit():
            size_bytes = int(size_text)
            if size_bytes < min_bytes or size_bytes > max_bytes:
                continue

        doc_url = _normalize_edgar_href(doc_cell["hrefs"][0], base_url)
        path_lower = doc_url.split("?", 1)[0].lower()
        if not path_lower.endswith((".htm", ".html", ".txt")):
            continue

        exhibits.append(
            {
                "exhibit_type": exhibit_type,
                "description": description,
                "document_name": doc_cell["text"],
                "url": doc_url,
                "size_bytes": size_bytes,
            }
        )
    return exhibits


def render_text_to_pdf(
    text: str,
    out_path: Path,
    header_banner: str,
    max_pages: int = 12,
) -> int:
    """Render clean plain text into a paginated Letter-size PDF with optional max_pages cap."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wrapped_lines: list[str] = []
    for para in text.splitlines():
        if not para.strip():
            wrapped_lines.append("")
            continue
        wrapped_lines.extend(
            textwrap.wrap(
                para,
                width=92,
                break_long_words=True,
                break_on_hyphens=False,
            )
        )

    pdf = pymupdf.open()
    page = pdf.new_page(width=612, height=792)
    y = 48.0
    if header_banner:
        page.insert_text((44.0, y), header_banner[:96], fontsize=8.0, fontname="helv")
        y += 18.0

    truncated = False
    for line in wrapped_lines:
        if y > 744.0:
            if max_pages > 0 and len(pdf) >= max_pages:
                truncated = True
                break
            page = pdf.new_page(width=612, height=792)
            y = 48.0
        if not line:
            y += 8.0
            continue
        page.insert_text((44.0, y), line, fontsize=8.5, fontname="helv")
        y += 12.2

    if truncated and len(pdf) > 0:
        pdf[-1].insert_text(
            (44.0, 766.0),
            f"[TRUNCATED AT {max_pages} PAGES FOR BENCHMARKING - PUBLIC SEC EDGAR EXHIBIT]",
            fontsize=7.5,
            fontname="helv",
        )

    page_count = len(pdf)
    pdf.save(str(out_path))
    pdf.close()
    return page_count


def _default_http_get(url: str, user_agent: str) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept-Encoding": "identity",
        },
    )
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        return resp.read()


def _safe_slug(value: str, max_len: int = 36) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return (slug[:max_len] or "filer").strip("_")


def fetch_edgar_contracts(
    output_dir: str | Path,
    limit: int = 5,
    max_pages: int = 12,
    output_format: str = "pdf",
    user_agent: str | None = None,
    ciks: tuple[str, ...] | list[str] = DEFAULT_CIKS,
    delay_sec: float = 0.25,
    http_get: HttpGetFn | None = None,
) -> dict[str, Any]:
    """Fetch up to `limit` public SEC EDGAR EX-10 / EX-2 contracts and write manifest.json."""
    if output_format not in {"pdf", "txt"}:
        raise ValueError("output_format must be 'pdf' or 'txt'.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ua = (user_agent or os.getenv("SEC_EDGAR_USER_AGENT") or DEFAULT_USER_AGENT).strip()
    getter = http_get or _default_http_get

    documents: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    for raw_cik in ciks:
        if len(documents) >= limit:
            break
        cik_padded = str(raw_cik).strip().zfill(10)
        cik_int = int(cik_padded)
        sub_url = f"https://data.sec.gov/submissions/CIK{cik_padded}.json"
        try:
            sub_raw = getter(sub_url, ua)
            sub_data = json.loads(sub_raw.decode("utf-8", errors="replace"))
        except (urllib.error.URLError, json.JSONDecodeError, OSError):
            continue

        if delay_sec > 0:
            time.sleep(delay_sec)

        company_name = str(sub_data.get("name") or f"CIK_{cik_padded}")
        recent = sub_data.get("filings", {}).get("recent", {})
        accessions = recent.get("accessionNumber", [])
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])

        for acc, form, fdate in zip(accessions, forms, dates):
            if len(documents) >= limit:
                break
            if str(form).upper() not in {"10-K", "10-Q", "8-K"}:
                continue

            acc_nodash = str(acc).replace("-", "")
            index_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{acc}-index.htm"
            try:
                index_html = getter(index_url, ua).decode("utf-8", errors="replace")
            except (urllib.error.URLError, OSError):
                continue

            if delay_sec > 0:
                time.sleep(delay_sec)

            exhibits = parse_filing_index_exhibits(index_html)
            for ex in exhibits:
                if len(documents) >= limit:
                    break
                ex_url = ex["url"]
                if ex_url in seen_urls:
                    continue
                seen_urls.add(ex_url)

                try:
                    raw_bytes = getter(ex_url, ua)
                except (urllib.error.URLError, OSError):
                    continue

                if delay_sec > 0:
                    time.sleep(delay_sec)

                raw_text = raw_bytes.decode("utf-8", errors="replace")
                if ex_url.lower().endswith((".htm", ".html")):
                    clean_text = html_to_clean_text(raw_text)
                else:
                    clean_text = "\n".join(" ".join(ln.split()) for ln in raw_text.splitlines()).strip()

                if len(clean_text) < 1500:
                    continue

                idx_num = len(documents) + 1
                ex_slug = _safe_slug(ex["exhibit_type"], max_len=12)
                co_slug = _safe_slug(company_name, max_len=24)
                stem = f"{idx_num:02d}_{co_slug}_{ex_slug}_{fdate}"
                banner = (
                    f"PUBLIC SEC EDGAR EXHIBIT | {company_name} | Form {form} ({fdate}) | {ex['exhibit_type']}"
                )

                if output_format == "pdf":
                    target_path = out_dir / f"{stem}.pdf"
                    pages = render_text_to_pdf(
                        clean_text,
                        target_path,
                        header_banner=banner,
                        max_pages=max_pages,
                    )
                else:
                    target_path = out_dir / f"{stem}.txt"
                    target_path.write_text(f"{banner}\n\n{clean_text}\n", encoding="utf-8")
                    pages = max(1, len(clean_text) // 3500 + 1)

                documents.append(
                    {
                        "filename": target_path.name,
                        "format": output_format,
                        "company": company_name,
                        "cik": cik_padded,
                        "form": form,
                        "filing_date": fdate,
                        "accession_number": acc,
                        "exhibit_type": ex["exhibit_type"],
                        "description": ex["description"],
                        "source_url": ex_url,
                        "page_count": pages,
                        "char_count": len(clean_text),
                        "doc_sha256": compute_file_sha256(target_path),
                    }
                )
                # Take at most 1 exhibit per filing to maximize issuer/contract diversity
                break

    manifest = {
        "corpus_name": "sec-edgar-public-contracts",
        "document_count": len(documents),
        "max_pages_per_doc": max_pages,
        "documents": documents,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch public SEC EDGAR EX-10 / EX-2 material contracts for stress-testing."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "data" / "sec_edgar_corpus",
        help="Destination folder for fetched contracts and manifest.json.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Maximum number of unique contracts to download (default: 5).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=12,
        help="Max rendered PDF pages per exhibit (0 = full unclipped exhibit).",
    )
    parser.add_argument(
        "--format",
        choices=["pdf", "txt"],
        default="pdf",
        help="Output file format (pdf or txt).",
    )
    parser.add_argument(
        "--user-agent",
        type=str,
        default=None,
        help="SEC EDGAR Fair-Access User-Agent header (or set SEC_EDGAR_USER_AGENT).",
    )
    parser.add_argument(
        "--delay-sec",
        type=float,
        default=0.25,
        help="Delay between SEC HTTP requests in seconds.",
    )
    args = parser.parse_args()

    manifest = fetch_edgar_contracts(
        output_dir=args.output_dir,
        limit=args.limit,
        max_pages=args.max_pages,
        output_format=args.format,
        user_agent=args.user_agent,
        delay_sec=args.delay_sec,
    )
    print(
        f"Fetched {manifest['document_count']} public SEC EDGAR contracts into {args.output_dir}"
    )
    for doc in manifest["documents"]:
        print(
            f"  - {doc['filename']} ({doc['page_count']} pages, {doc['exhibit_type']} from {doc['company']})"
        )


if __name__ == "__main__":
    main()
