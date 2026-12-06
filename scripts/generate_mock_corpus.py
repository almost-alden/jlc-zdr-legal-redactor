"""Generate 10 completely synthetic legal documents with planted ground-truth spans."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import docx
from docx.shared import Pt
import pymupdf

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ingest import ingest_document, locate_span


def _corpus_specs() -> list[dict[str, Any]]:
    """Return 10 realistic, completely synthetic legal document blueprints with ground-truth entities."""
    return [
        {
            "filename": "01_commercial_lease_meridian_tower.pdf",
            "format": "pdf",
            "doc_type": "Commercial Lease",
            "pages": [
                [
                    "SYNTHETIC TEST DOCUMENT - NO REAL CLIENT DATA",
                    "COMMERCIAL OFFICE LEASE AGREEMENT",
                    "PRIVILEGED & CONFIDENTIAL",
                    "Matter No.: MTR-2026-4101",
                    "Effective Date: January 15, 2026",
                    "",
                    "1. PARTIES AND PREMISES",
                    "Landlord: Meridian Tower Properties LLC",
                    "Landlord Tax ID: 84-2910445",
                    "Landlord Notice Address: 450 Lexington Avenue, Suite 1400",
                    "Tenant: Cascade Cloud Partners",
                    "Tenant Guarantor SSN: 901-00-4412",
                    "Tenant Contact Email: leasing.legal@cascade-synth.example",
                    "Tenant Contact Phone: (555) 014-2280",
                    "",
                    "2. RENT AND FINANCIAL COVENANTS",
                    "Tenant agrees to pay initial base rent of $1,850,000 per annum.",
                    "Tenant shall maintain a letter of credit security deposit of $450,000.",
                ],
                [
                    "SYNTHETIC TEST DOCUMENT - PAGE 2",
                    "3. WIRE AND ESCROW INSTRUCTIONS",
                    "Escrow Routing: 021000021",
                    "Escrow Account No.: 88401922014",
                    "Payment Confirmation Contact: treasury@meridian-synth.example",
                    "",
                    "4. OUTSIDE COUNSEL BILLING CARVE-OUT",
                    "OCG Exception: Outside real estate counsel may bill senior partner time above cap for environmental zoning variance filings.",
                    "Commencement Date: March 01, 2026",
                ],
            ],
            "ground_truth": [
                ("PRIVILEGED & CONFIDENTIAL", "PRIVILEGE_MARKER"),
                ("MTR-2026-4101", "MATTER_ID"),
                ("January 15, 2026", "DATE"),
                ("Meridian Tower Properties LLC", "CLIENT_IDENTITY"),
                ("84-2910445", "EIN"),
                ("450 Lexington Avenue, Suite 1400", "STREET_ADDRESS"),
                ("Cascade Cloud Partners", "CLIENT_IDENTITY"),
                ("901-00-4412", "SSN"),
                ("leasing.legal@cascade-synth.example", "EMAIL"),
                ("(555) 014-2280", "PHONE"),
                ("$1,850,000", "DEAL_DOLLAR_AMOUNT"),
                ("$450,000", "DEAL_DOLLAR_AMOUNT"),
                ("021000021", "ROUTING_NUMBER"),
                ("88401922014", "BANK_ACCOUNT"),
                ("treasury@meridian-synth.example", "EMAIL"),
                (
                    "OCG Exception: Outside real estate counsel may bill senior partner time above cap for environmental zoning variance filings.",
                    "OCG_EXCEPTION",
                ),
                ("March 01, 2026", "DATE"),
            ],
        },
        {
            "filename": "02_commercial_lease_harborview_retail.docx",
            "format": "docx",
            "doc_type": "Commercial Lease Amendment",
            "pages": [
                [
                    "SYNTHETIC TEST DOCUMENT - NO REAL CLIENT DATA",
                    "FIRST AMENDMENT TO RETAIL LEASE",
                    "ATTORNEY-CLIENT PRIVILEGED & CONFIDENTIAL",
                    "Matter ID: MTR-2026-4102",
                    "Execution Date: February 10, 2026",
                    "Lessor: Harborview Plaza Holdings",
                    "Lessee: Pacific Roasters Inc.",
                    "Lessee FEIN: 73-9182041",
                    "Premises: 780 Embarcadero Boulevard, Suite 210",
                    "Authorized Officer Email: counsel@pacificroast-synth.example",
                    "Telephone: 555-019-3310",
                    "Tenant Improvement Allowance: $625,000",
                    "Revised Annual Base Rent: $980,000",
                ],
                [
                    "SYNTHETIC TEST DOCUMENT - PAGE 2",
                    "REVISED RENT REMITTANCE SCHEDULE",
                    "ABA: 121000358",
                    "Account Number: 4401928371",
                    "Billing Carve-Out: Local municipal permitting hours are excluded from fixed fee lease review scope.",
                    "Renewal Option Deadline: 2027-06-30",
                ],
            ],
            "ground_truth": [
                ("ATTORNEY-CLIENT PRIVILEGED & CONFIDENTIAL", "PRIVILEGE_MARKER"),
                ("MTR-2026-4102", "MATTER_ID"),
                ("February 10, 2026", "DATE"),
                ("Harborview Plaza Holdings", "CLIENT_IDENTITY"),
                ("Pacific Roasters Inc.", "CLIENT_IDENTITY"),
                ("73-9182041", "EIN"),
                ("780 Embarcadero Boulevard, Suite 210", "STREET_ADDRESS"),
                ("counsel@pacificroast-synth.example", "EMAIL"),
                ("555-019-3310", "PHONE"),
                ("$625,000", "DEAL_DOLLAR_AMOUNT"),
                ("$980,000", "DEAL_DOLLAR_AMOUNT"),
                ("121000358", "ROUTING_NUMBER"),
                ("4401928371", "BANK_ACCOUNT"),
                (
                    "Billing Carve-Out: Local municipal permitting hours are excluded from fixed fee lease review scope.",
                    "OCG_EXCEPTION",
                ),
                ("2027-06-30", "DATE"),
            ],
        },
        {
            "filename": "03_mutual_nda_vanguard_helios.pdf",
            "format": "pdf",
            "doc_type": "Mutual NDA",
            "pages": [
                [
                    "SYNTHETIC TEST DOCUMENT - NO REAL CLIENT DATA",
                    "MUTUAL NON-DISCLOSURE AGREEMENT",
                    "PRIVILEGED AND CONFIDENTIAL",
                    "Engagement No.: ENG-2026-5501",
                    "Dated: April 02, 2026",
                    "",
                    "1. DISCLOSING AND RECEIVING PARTIES",
                    "Party A: Vanguard Robotics Inc.",
                    "Party A EIN: 91-4402819",
                    "Party A Address: 1200 Sand Hill Road, Suite 300",
                    "Party B: Helios Semiconductor Holdings",
                    "Transaction Codename: Project Helios",
                    "Notice Email: gc@vanguard-synth.example",
                    "Notice Phone: +1-555-018-4400",
                ],
                [
                    "SYNTHETIC TEST DOCUMENT - PAGE 2",
                    "2. LIQUIDATED DAMAGES AND STANDSTILL",
                    "Agreed Liquidated Damages Cap: $5,000,000",
                    "Counsel Mental Impression: Counterparty board sensitivity around chiplet yield telemetry requires tight clean-team ring-fencing.",
                    "Secondary Contact Email: ip.desk@helios-synth.example",
                    "Expiration Date: 2028-04-02",
                ],
            ],
            "ground_truth": [
                ("PRIVILEGED AND CONFIDENTIAL", "PRIVILEGE_MARKER"),
                ("ENG-2026-5501", "MATTER_ID"),
                ("April 02, 2026", "DATE"),
                ("Vanguard Robotics Inc.", "CLIENT_IDENTITY"),
                ("91-4402819", "EIN"),
                ("1200 Sand Hill Road, Suite 300", "STREET_ADDRESS"),
                ("Helios Semiconductor Holdings", "CLIENT_IDENTITY"),
                ("Project Helios", "CLIENT_IDENTITY"),
                ("gc@vanguard-synth.example", "EMAIL"),
                ("+1-555-018-4400", "PHONE"),
                ("$5,000,000", "DEAL_DOLLAR_AMOUNT"),
                (
                    "Counsel Mental Impression: Counterparty board sensitivity around chiplet yield telemetry requires tight clean-team ring-fencing.",
                    "PRIVILEGE_MARKER",
                ),
                ("ip.desk@helios-synth.example", "EMAIL"),
                ("2028-04-02", "DATE"),
            ],
        },
        {
            "filename": "04_unilateral_nda_biotech_licensing.txt",
            "format": "txt",
            "doc_type": "Unilateral NDA",
            "pages": [
                [
                    "SYNTHETIC TEST DOCUMENT - NO REAL CLIENT DATA",
                    "UNILATERAL CONFIDENTIALITY AND LICENSING EVALUATION AGREEMENT",
                    "ATTORNEY WORK PRODUCT",
                    "File No.: FIL-2026-7712",
                    "Effective Date: May 18, 2026",
                    "",
                    "Disclosing Entity: Aethelgard BioSciences",
                    "Tax ID: 52-8812034",
                    "Principal Inventor SSN: 902-00-7183",
                    "Headquarters: 310 Kendall Square Plaza, Suite 900",
                    "Evaluator Entity: Summit Pharma Partners",
                    "Evaluation Codename: Project Helix",
                    "Designated Contact: licensing@aethelgard-synth.example",
                    "Phone: (555) 012-7745",
                ],
                [
                    "SYNTHETIC TEST DOCUMENT - PAGE 2",
                    "Potential Milestone Valuation: $35,000,000",
                    "Upfront Exclusivity Option Fee: $2,250,000",
                    "OCG Exception: Patent prosecution specialists may apply blended partner rates during freedom-to-operate diligence.",
                    "Audit Cut-Off Date: 11/30/2026",
                ],
            ],
            "ground_truth": [
                ("ATTORNEY WORK PRODUCT", "PRIVILEGE_MARKER"),
                ("FIL-2026-7712", "MATTER_ID"),
                ("May 18, 2026", "DATE"),
                ("Aethelgard BioSciences", "CLIENT_IDENTITY"),
                ("52-8812034", "EIN"),
                ("902-00-7183", "SSN"),
                ("310 Kendall Square Plaza, Suite 900", "STREET_ADDRESS"),
                ("Summit Pharma Partners", "CLIENT_IDENTITY"),
                ("Project Helix", "CLIENT_IDENTITY"),
                ("licensing@aethelgard-synth.example", "EMAIL"),
                ("(555) 012-7745", "PHONE"),
                ("$35,000,000", "DEAL_DOLLAR_AMOUNT"),
                ("$2,250,000", "DEAL_DOLLAR_AMOUNT"),
                (
                    "OCG Exception: Patent prosecution specialists may apply blended partner rates during freedom-to-operate diligence.",
                    "OCG_EXCEPTION",
                ),
                ("11/30/2026", "DATE"),
            ],
        },
        {
            "filename": "05_ma_term_sheet_project_titan.pdf",
            "format": "pdf",
            "doc_type": "M&A Term Sheet",
            "pages": [
                [
                    "SYNTHETIC TEST DOCUMENT - NO REAL CLIENT DATA",
                    "CONFIDENTIAL INDICATIVE ACQUISITION TERM SHEET",
                    "ATTORNEY-CLIENT PRIVILEGED // WORK PRODUCT",
                    "Transaction Matter No.: MTR-2026-9001",
                    "Term Sheet Date: June 08, 2026",
                    "",
                    "1. TRANSACTION OVERVIEW",
                    "Codename: Project Titan",
                    "Acquirer: Ironclad Capital Partners",
                    "Acquirer FEIN: 38-7719204",
                    "Target Company: Redstone Cyber Holdings",
                    "Target Address: 900 Congress Avenue, Floor 12",
                    "Lead Deal Partner Email: mna.lead@ironclad-synth.example",
                    "Direct Line: (555) 017-9901",
                ],
                [
                    "SYNTHETIC TEST DOCUMENT - PAGE 2",
                    "2. VALUATION AND ESCROW TERMS",
                    "Aggregate Purchase Price of $245,000,000 on a cash-free, debt-free basis.",
                    "Reverse Breakup Fee of $12,250,000 payable upon regulatory termination.",
                    "Earnout Cap of $30,000,000 tied to ARR retention.",
                    "Escrow ABA: 071000013",
                    "Escrow Account No.: 77102938475",
                    "Seller Founder SSN: 903-00-5192",
                    "Privileged Strategy Note: HSR second-request risk is elevated in Midwest overlap markets.",
                    "Exclusivity Expiry: July 31, 2026",
                ],
            ],
            "ground_truth": [
                ("ATTORNEY-CLIENT PRIVILEGED // WORK PRODUCT", "PRIVILEGE_MARKER"),
                ("MTR-2026-9001", "MATTER_ID"),
                ("June 08, 2026", "DATE"),
                ("Project Titan", "CLIENT_IDENTITY"),
                ("Ironclad Capital Partners", "CLIENT_IDENTITY"),
                ("38-7719204", "EIN"),
                ("Redstone Cyber Holdings", "CLIENT_IDENTITY"),
                ("900 Congress Avenue, Floor 12", "STREET_ADDRESS"),
                ("mna.lead@ironclad-synth.example", "EMAIL"),
                ("(555) 017-9901", "PHONE"),
                ("$245,000,000", "DEAL_DOLLAR_AMOUNT"),
                ("$12,250,000", "DEAL_DOLLAR_AMOUNT"),
                ("$30,000,000", "DEAL_DOLLAR_AMOUNT"),
                ("071000013", "ROUTING_NUMBER"),
                ("77102938475", "BANK_ACCOUNT"),
                ("903-00-5192", "SSN"),
                (
                    "Privileged Strategy Note: HSR second-request risk is elevated in Midwest overlap markets.",
                    "PRIVILEGE_MARKER",
                ),
                ("July 31, 2026", "DATE"),
            ],
        },
        {
            "filename": "06_ma_term_sheet_carveout_divestiture.docx",
            "format": "docx",
            "doc_type": "M&A Carve-Out Term Sheet",
            "pages": [
                [
                    "SYNTHETIC TEST DOCUMENT - NO REAL CLIENT DATA",
                    "CARVE-OUT DIVESTITURE LETTER OF INTENT",
                    "PRIVILEGED & CONFIDENTIAL",
                    "Client No.: CL-2026-3309",
                    "Issue Date: July 12, 2026",
                    "Deal Code: Project Orion",
                    "Seller: Atlas Logistics Corp.",
                    "Buyer: Crestline Infrastructure LLC",
                    "Seller Tax ID: 61-5520918",
                    "Closing Location: 200 Peachtree Street, Suite 2200",
                    "Deal Counsel Email: carveout@crestline-synth.example",
                    "Phone: 555-016-8822",
                ],
                [
                    "SYNTHETIC TEST DOCUMENT - PAGE 2",
                    "CONSIDERATION AND STAFFING TERMS",
                    "Headline Enterprise Value of $118,500,000 subject to working capital true-up.",
                    "Indemnity Escrow Account: $9,500,000",
                    "Staffing Waiver: Buyer approves two second-year tax associates on TSA transition drafting without prior sign-off.",
                    "Target Closing Date: 2026-10-15",
                ],
            ],
            "ground_truth": [
                ("PRIVILEGED & CONFIDENTIAL", "PRIVILEGE_MARKER"),
                ("CL-2026-3309", "MATTER_ID"),
                ("July 12, 2026", "DATE"),
                ("Project Orion", "CLIENT_IDENTITY"),
                ("Atlas Logistics Corp.", "CLIENT_IDENTITY"),
                ("Crestline Infrastructure LLC", "CLIENT_IDENTITY"),
                ("61-5520918", "EIN"),
                ("200 Peachtree Street, Suite 2200", "STREET_ADDRESS"),
                ("carveout@crestline-synth.example", "EMAIL"),
                ("555-016-8822", "PHONE"),
                ("$118,500,000", "DEAL_DOLLAR_AMOUNT"),
                ("$9,500,000", "DEAL_DOLLAR_AMOUNT"),
                (
                    "Staffing Waiver: Buyer approves two second-year tax associates on TSA transition drafting without prior sign-off.",
                    "OCG_EXCEPTION",
                ),
                ("2026-10-15", "DATE"),
            ],
        },
        {
            "filename": "07_outside_counsel_guidelines_apex_bank.pdf",
            "format": "pdf",
            "doc_type": "Outside Counsel Guidelines",
            "pages": [
                [
                    "SYNTHETIC TEST DOCUMENT - NO REAL CLIENT DATA",
                    "OUTSIDE COUNSEL BILLING AND SECURITY GUIDELINES",
                    "PRIVILEGED & CONFIDENTIAL",
                    "Engagement ID: ENG-2026-1190",
                    "Effective Date: August 01, 2026",
                    "",
                    "1. CLIENT INFORMATION",
                    "Issuing Institution: Apex National Bank",
                    "Institution EIN: 22-8840192",
                    "Legal Ops Address: 55 Water Street, Floor 18",
                    "Legal Operations Email: legal.ops@apexbank-synth.example",
                    "Helpdesk Phone: (555) 011-6040",
                    "Annual Portfolio Retainer Cap of $4,200,000 across regulatory matters.",
                ],
                [
                    "SYNTHETIC TEST DOCUMENT - PAGE 2",
                    "2. RATE FREEZE AND AUDIT EXCEPTIONS",
                    "Rate Freeze Exception: Cyber-incident response partners are exempt from the 2026 rate freeze for 72-hour breach triage.",
                    "OCG Exception: Outside counsel may utilize zero-data-retention local GPU redaction tools without cloud telemetry.",
                    "Reimbursement Routing: 026009593",
                    "Trust Account No.: 5510298311",
                    "Compliance Review Date: 2027-01-15",
                ],
            ],
            "ground_truth": [
                ("PRIVILEGED & CONFIDENTIAL", "PRIVILEGE_MARKER"),
                ("ENG-2026-1190", "MATTER_ID"),
                ("August 01, 2026", "DATE"),
                ("Apex National Bank", "CLIENT_IDENTITY"),
                ("22-8840192", "EIN"),
                ("55 Water Street, Floor 18", "STREET_ADDRESS"),
                ("legal.ops@apexbank-synth.example", "EMAIL"),
                ("(555) 011-6040", "PHONE"),
                ("$4,200,000", "DEAL_DOLLAR_AMOUNT"),
                (
                    "Rate Freeze Exception: Cyber-incident response partners are exempt from the 2026 rate freeze for 72-hour breach triage.",
                    "OCG_EXCEPTION",
                ),
                (
                    "OCG Exception: Outside counsel may utilize zero-data-retention local GPU redaction tools without cloud telemetry.",
                    "OCG_EXCEPTION",
                ),
                ("026009593", "ROUTING_NUMBER"),
                ("5510298311", "BANK_ACCOUNT"),
                ("2027-01-15", "DATE"),
            ],
        },
        {
            "filename": "08_outside_counsel_guidelines_northstar_health.txt",
            "format": "txt",
            "doc_type": "Outside Counsel Guidelines",
            "pages": [
                [
                    "SYNTHETIC TEST DOCUMENT - NO REAL CLIENT DATA",
                    "OUTSIDE COUNSEL GUIDELINES - HEALTHCARE COMPLIANCE",
                    "ATTORNEY-CLIENT PRIVILEGED",
                    "Matter No.: MTR-2026-2244",
                    "Policy Effective Date: September 05, 2026",
                    "",
                    "Client Organization: Northstar Regional Health",
                    "Employer Identification Number: 47-3301982",
                    "Compliance Officer SSN: 904-00-8831",
                    "Corporate Office: 800 Nicollet Mall, Suite 600",
                    "Billing Contact: ebilling@northstar-synth.example",
                    "Telephone: (555) 013-9400",
                ],
                [
                    "SYNTHETIC TEST DOCUMENT - PAGE 2",
                    "Single-Matter Budget Threshold: $750,000",
                    "Alternative Fee Cap: Fixed quarterly HIPAA advisory fee capped at $185,000 excluding OCR subpoena defense.",
                    "OCG Exception: Paralegal privilege-logging time is reimbursable during multi-state CID productions.",
                    "Policy Sunset Date: 12/31/2027",
                ],
            ],
            "ground_truth": [
                ("ATTORNEY-CLIENT PRIVILEGED", "PRIVILEGE_MARKER"),
                ("MTR-2026-2244", "MATTER_ID"),
                ("September 05, 2026", "DATE"),
                ("Northstar Regional Health", "CLIENT_IDENTITY"),
                ("47-3301982", "EIN"),
                ("904-00-8831", "SSN"),
                ("800 Nicollet Mall, Suite 600", "STREET_ADDRESS"),
                ("ebilling@northstar-synth.example", "EMAIL"),
                ("(555) 013-9400", "PHONE"),
                ("$750,000", "DEAL_DOLLAR_AMOUNT"),
                (
                    "Alternative Fee Cap: Fixed quarterly HIPAA advisory fee capped at $185,000 excluding OCR subpoena defense.",
                    "OCG_EXCEPTION",
                ),
                (
                    "OCG Exception: Paralegal privilege-logging time is reimbursable during multi-state CID productions.",
                    "OCG_EXCEPTION",
                ),
                ("12/31/2027", "DATE"),
            ],
        },
        {
            "filename": "09_litigation_hold_privilege_memo.pdf",
            "format": "pdf",
            "doc_type": "Litigation Hold & Privilege Memo",
            "pages": [
                [
                    "SYNTHETIC TEST DOCUMENT - NO REAL CLIENT DATA",
                    "LITIGATION HOLD AND PRIVILEGE PRESERVATION MEMORANDUM",
                    "ATTORNEY-CLIENT PRIVILEGED & WORK PRODUCT",
                    "SUBJECT TO FRE 408",
                    "Matter ID: MTR-2026-6670",
                    "Memorandum Date: October 04, 2026",
                    "",
                    "Client: Silverline Aerospace Corp.",
                    "Custodian SSN: 905-00-2319",
                    "Preservation Address: 1500 Space Park Drive, Suite 410",
                    "Litigation Hold Desk: hold.notice@silverline-synth.example",
                    "Hotline: 555-015-1122",
                ],
                [
                    "SYNTHETIC TEST DOCUMENT - PAGE 2",
                    "SETTLEMENT AUTHORITY AND MENTAL IMPRESSIONS",
                    "Board Settlement Authority of $18,750,000 authorized exclusively for pre-trial mediation.",
                    "Litigation Reserve Assessment: Outside trial counsel estimates worst-case exposure at $24,000,000 prior to Daubert motions.",
                    "Counsel Mental Impression: Key witness recollection on supplier tolerance testing remains privileged work product.",
                    "Preservation Confirmation Due: 2026-10-18",
                ],
            ],
            "ground_truth": [
                ("ATTORNEY-CLIENT PRIVILEGED & WORK PRODUCT", "PRIVILEGE_MARKER"),
                ("SUBJECT TO FRE 408", "PRIVILEGE_MARKER"),
                ("MTR-2026-6670", "MATTER_ID"),
                ("October 04, 2026", "DATE"),
                ("Silverline Aerospace Corp.", "CLIENT_IDENTITY"),
                ("905-00-2319", "SSN"),
                ("1500 Space Park Drive, Suite 410", "STREET_ADDRESS"),
                ("hold.notice@silverline-synth.example", "EMAIL"),
                ("555-015-1122", "PHONE"),
                ("$18,750,000", "DEAL_DOLLAR_AMOUNT"),
                (
                    "Litigation Reserve Assessment: Outside trial counsel estimates worst-case exposure at $24,000,000 prior to Daubert motions.",
                    "PRIVILEGE_MARKER",
                ),
                (
                    "Counsel Mental Impression: Key witness recollection on supplier tolerance testing remains privileged work product.",
                    "PRIVILEGE_MARKER",
                ),
                ("2026-10-18", "DATE"),
            ],
        },
        {
            "filename": "10_joint_defense_common_interest_agreement.docx",
            "format": "docx",
            "doc_type": "Joint Defense Agreement",
            "pages": [
                [
                    "SYNTHETIC TEST DOCUMENT - NO REAL CLIENT DATA",
                    "JOINT DEFENSE AND COMMON INTEREST AGREEMENT",
                    "COMMON INTEREST PRIVILEGE",
                    "JOINT DEFENSE PRIVILEGED",
                    "File ID: JDA-2026-9920",
                    "Agreement Date: November 11, 2026",
                    "Co-Defendant A: Beacon Financial Holdings",
                    "Co-Defendant B: Granite Maritime LLC",
                    "Co-Defendant A EIN: 19-6620411",
                    "Coordinator Address: 601 Pennsylvania Avenue, Suite 700",
                    "Common Interest Liaison: jda.liaison@beacon-synth.example",
                    "Direct Phone: (555) 018-7733",
                ],
                [
                    "SYNTHETIC TEST DOCUMENT - PAGE 2",
                    "SHARED EXPERT COST SHARING AND PRIVILEGE RULES",
                    "Shared Forensic Expert Budget: $1,400,000",
                    "Cost-Share ABA: 054001204",
                    "Cost-Share Account No.: 3309182746",
                    "OCG Exception: Joint defense e-discovery hosting vendor invoices shall be split 50/50 outside individual firm caps.",
                    "Counsel Mental Impression: Coordination on expert damages rebuttal preserves common-interest privilege across both defenses.",
                    "Withdrawal Notice Period Deadline: 2026-12-20",
                ],
            ],
            "ground_truth": [
                ("COMMON INTEREST PRIVILEGE", "PRIVILEGE_MARKER"),
                ("JOINT DEFENSE PRIVILEGED", "PRIVILEGE_MARKER"),
                ("JDA-2026-9920", "MATTER_ID"),
                ("November 11, 2026", "DATE"),
                ("Beacon Financial Holdings", "CLIENT_IDENTITY"),
                ("Granite Maritime LLC", "CLIENT_IDENTITY"),
                ("19-6620411", "EIN"),
                ("601 Pennsylvania Avenue, Suite 700", "STREET_ADDRESS"),
                ("jda.liaison@beacon-synth.example", "EMAIL"),
                ("(555) 018-7733", "PHONE"),
                ("$1,400,000", "DEAL_DOLLAR_AMOUNT"),
                ("054001204", "ROUTING_NUMBER"),
                ("3309182746", "BANK_ACCOUNT"),
                (
                    "OCG Exception: Joint defense e-discovery hosting vendor invoices shall be split 50/50 outside individual firm caps.",
                    "OCG_EXCEPTION",
                ),
                (
                    "Counsel Mental Impression: Coordination on expert damages rebuttal preserves common-interest privilege across both defenses.",
                    "PRIVILEGE_MARKER",
                ),
                ("2026-12-20", "DATE"),
            ],
        },
    ]


def _write_pdf(pages: list[list[str]], out_path: Path) -> None:
    """Render synthetic multi-page PDF with clean single-line layout so offsets align accurately."""
    pdf = pymupdf.open()
    for page_lines in pages:
        page = pdf.new_page(width=612, height=792)
        y = 56.0
        for line in page_lines:
            if not line:
                y += 10.0
                continue
            # Use compact font size for long legal clauses so they stay intact on one line
            fontsize = 8.2 if len(line) > 85 else 9.5
            page.insert_text((44.0, y), line, fontsize=fontsize, fontname="helv")
            y += 16.0
    pdf.save(str(out_path))
    pdf.close()


def _write_docx(pages: list[list[str]], out_path: Path) -> None:
    """Render synthetic multi-page DOCX with explicit page breaks."""
    document = docx.Document()
    normal_style = document.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)

    for page_idx, page_lines in enumerate(pages):
        if page_idx > 0:
            document.add_page_break()
        for line in page_lines:
            if line:
                document.add_paragraph(line)
    document.save(str(out_path))


def _write_txt(pages: list[list[str]], out_path: Path) -> None:
    """Render synthetic multi-page TXT separated by form-feeds."""
    rendered_pages = ["\n".join(lines) for lines in pages]
    out_path.write_text("\f".join(rendered_pages) + "\n", encoding="utf-8")


def generate_corpus(output_dir: str | Path) -> dict[str, Any]:
    """Generate all 10 synthetic documents and aligned ground_truth.json."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = _corpus_specs()
    manifest_docs: list[dict[str, Any]] = []

    for spec in specs:
        target = out_dir / spec["filename"]
        fmt = spec["format"]
        if fmt == "pdf":
            _write_pdf(spec["pages"], target)
        elif fmt == "docx":
            _write_docx(spec["pages"], target)
        elif fmt == "txt":
            _write_txt(spec["pages"], target)
        else:
            raise ValueError(f"Unsupported format in spec: {fmt}")

        ingested = ingest_document(target)
        gt_spans: list[dict[str, Any]] = []
        search_cursor = 0
        for entity_text, category in spec["ground_truth"]:
            idx = ingested.full_text.find(entity_text, search_cursor)
            if idx == -1:
                idx = ingested.full_text.find(entity_text)
            if idx == -1:
                raise RuntimeError(
                    f"Ground truth span {entity_text!r} ({category}) not found in ingested "
                    f"document {target.name}!\nExtracted text:\n{ingested.full_text}"
                )
            end = idx + len(entity_text)
            page, line = locate_span(ingested, idx, end)
            gt_spans.append(
                {
                    "text": entity_text,
                    "category": category,
                    "start": idx,
                    "end": end,
                    "page": page,
                    "line": line,
                }
            )
            search_cursor = end

        manifest_docs.append(
            {
                "filename": spec["filename"],
                "format": fmt,
                "doc_type": spec["doc_type"],
                "document_id": ingested.document_id,
                "doc_sha256": ingested.doc_sha256,
                "page_count": ingested.page_count,
                "ground_truth": gt_spans,
            }
        )

    ground_truth_payload = {
        "corpus_name": "jlc-zdr-synthetic-legal-v1",
        "document_count": len(manifest_docs),
        "documents": manifest_docs,
    }
    gt_path = out_dir / "ground_truth.json"
    gt_path.write_text(json.dumps(ground_truth_payload, indent=2), encoding="utf-8")
    return ground_truth_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic legal mock corpus.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "data" / "mock_corpus",
        help="Directory to write synthetic documents and ground_truth.json",
    )
    args = parser.parse_args()
    payload = generate_corpus(args.output_dir)
    total_gt = sum(len(d["ground_truth"]) for d in payload["documents"])
    print(
        f"Generated {payload['document_count']} synthetic legal documents "
        f"with {total_gt} aligned ground-truth spans in {args.output_dir}"
    )


if __name__ == "__main__":
    main()
