"""Offline unit tests for the public SEC EDGAR EX-10/EX-2 contract fetcher and unlabeled benchmark."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts.fetch_edgar_contracts import (
    fetch_edgar_contracts,
    html_to_clean_text,
    parse_filing_index_exhibits,
    render_text_to_pdf,
)
from src.ingest import ingest_document


def test_parse_filing_index_exhibits_filters_correctly() -> None:
    index_html = """
    <html><body>
      <table class="tableFile">
        <tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th><th>Size</th></tr>
        <tr>
          <td>1</td>
          <td>Form 10-K</td>
          <td><a href="/ix?doc=/Archives/edgar/data/789019/000095017024000001/msft-10k.htm">msft-10k.htm</a></td>
          <td>10-K</td>
          <td>950000</td>
        </tr>
        <tr>
          <td>2</td>
          <td>Credit Agreement</td>
          <td><a href="/ix?doc=/Archives/edgar/data/789019/000095017024000001/ex10_1.htm">ex10_1.htm</a></td>
          <td>EX-10.1</td>
          <td>145,200</td>
        </tr>
        <tr>
          <td>3</td>
          <td>Merger Agreement</td>
          <td><a href="/Archives/edgar/data/789019/000095017024000001/ex2_1.html">ex2_1.html</a></td>
          <td>EX-2.1</td>
          <td>220000</td>
        </tr>
        <tr>
          <td>4</td>
          <td>Tiny Stub</td>
          <td><a href="/Archives/edgar/data/789019/000095017024000001/ex10_tiny.htm">ex10_tiny.htm</a></td>
          <td>EX-10.2</td>
          <td>1200</td>
        </tr>
        <tr>
          <td>5</td>
          <td>CEO Certification</td>
          <td><a href="/Archives/edgar/data/789019/000095017024000001/ex31_1.htm">ex31_1.htm</a></td>
          <td>EX-31.1</td>
          <td>25000</td>
        </tr>
        <tr>
          <td>6</td>
          <td>XBRL Binary</td>
          <td><a href="/Archives/edgar/data/789019/000095017024000001/ex10_schema.xml">ex10_schema.xml</a></td>
          <td>EX-10.9</td>
          <td>55000</td>
        </tr>
      </table>
    </body></html>
    """
    exhibits = parse_filing_index_exhibits(index_html)
    assert len(exhibits) == 2
    assert exhibits[0]["exhibit_type"] == "EX-10.1"
    assert (
        exhibits[0]["url"]
        == "https://www.sec.gov/Archives/edgar/data/789019/000095017024000001/ex10_1.htm"
    )
    assert exhibits[0]["size_bytes"] == 145200
    assert exhibits[1]["exhibit_type"] == "EX-2.1"


def test_html_to_clean_text_strips_scripts_and_preserves_structure() -> None:
    raw = """
    <html>
      <head><title>Ignored Title</title><style>.x{color:red}</style></head>
      <body>
        <script>console.log("ignore me");</script>
        <h1>CREDIT AGREEMENT</h1>
        <p>Between <b>Acme Holdings LLC</b> &amp; <i>Apex National Bank</i>.</p>
        <table><tr><td>Facility Cap:</td><td>$500,000,000</td></tr></table>
      </body>
    </html>
    """
    cleaned = html_to_clean_text(raw)
    assert "Ignored Title" not in cleaned
    assert "console.log" not in cleaned
    assert "color:red" not in cleaned
    assert "CREDIT AGREEMENT" in cleaned
    assert "Acme Holdings LLC & Apex National Bank." in cleaned
    assert "Facility Cap: $500,000,000" in cleaned


def test_render_text_to_pdf_max_pages_and_ingest_roundtrip(tmp_path: Path) -> None:
    long_body = "\n".join(
        [f"Section {i}. Covenant regarding confidential borrower disclosures and $1,250,000 cap." for i in range(1, 220)]
    )
    pdf_path = tmp_path / "capped_contract.pdf"
    page_count = render_text_to_pdf(
        long_body,
        pdf_path,
        header_banner="PUBLIC SEC EDGAR EXHIBIT | Test Corp",
        max_pages=2,
    )
    assert page_count == 2
    ingested = ingest_document(pdf_path)
    assert ingested.page_count == 2
    assert "TRUNCATED AT 2 PAGES" in ingested.full_text
    assert "Section 1." in ingested.full_text


def test_fetch_edgar_contracts_offline_and_unlabeled_benchmark(tmp_path: Path) -> None:
    sub_url = "https://data.sec.gov/submissions/CIK0000789019.json"
    idx_url = "https://www.sec.gov/Archives/edgar/data/789019/000095017024000001/0000950170-24-000001-index.htm"
    ex_url = "https://www.sec.gov/Archives/edgar/data/789019/000095017024000001/msft_ex10_1.htm"

    long_contract_para = (
        "<p>CREDIT AND GUARANTY AGREEMENT among Meridian Holdings LLC, "
        "Apex National Bank as Administrative Agent, for an aggregate facility of $250,000,000. "
        "Notice Email: credit.desk@meridian-synth.example. Effective Date: October 15, 2025.</p>"
    ) * 25
    exhibit_html = f"<html><body><h1>EXHIBIT 10.1</h1>{long_contract_para}</body></html>"

    mock_responses: dict[str, bytes] = {
        sub_url: json.dumps(
            {
                "name": "MICROSOFT CORP",
                "filings": {
                    "recent": {
                        "accessionNumber": ["0000950170-24-000001"],
                        "form": ["10-K"],
                        "filingDate": ["2024-07-30"],
                    }
                },
            }
        ).encode("utf-8"),
        idx_url: (
            "<html><body><table class='tableFile'>"
            "<tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th><th>Size</th></tr>"
            "<tr><td>1</td><td>Material Credit Agreement</td>"
            "<td><a href='/ix?doc=/Archives/edgar/data/789019/000095017024000001/msft_ex10_1.htm'>msft_ex10_1.htm</a></td>"
            "<td>EX-10.1</td><td>85000</td></tr>"
            "</table></body></html>"
        ).encode("utf-8"),
        ex_url: exhibit_html.encode("utf-8"),
    }

    def fake_http_get(url: str, user_agent: str) -> bytes:
        assert "JLC-ZDR" in user_agent
        if url not in mock_responses:
            raise OSError(f"Unexpected URL: {url}")
        return mock_responses[url]

    edgar_dir = tmp_path / "sec_edgar_corpus"
    manifest = fetch_edgar_contracts(
        output_dir=edgar_dir,
        limit=1,
        max_pages=4,
        output_format="pdf",
        user_agent="JLC-ZDR-Test contact@example.com",
        ciks=["0000789019"],
        delay_sec=0.0,
        http_get=fake_http_get,
    )
    assert manifest["document_count"] == 1
    doc_info = manifest["documents"][0]
    assert doc_info["exhibit_type"] == "EX-10.1"
    pdf_file = edgar_dir / doc_info["filename"]
    assert pdf_file.exists()
    assert (edgar_dir / "manifest.json").exists()

    # Verify scripts/run_benchmark.py handles an unlabeled corpus folder (no ground_truth.json)
    out_dir = tmp_path / "bench_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "scripts" / "run_benchmark.py"),
            "--corpus-dir",
            str(edgar_dir),
            "--output-dir",
            str(out_dir),
            "--mode",
            "mock",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Audit Log Chain Verified: True (errors=0)" in proc.stdout
    assert doc_info["filename"] in proc.stdout
