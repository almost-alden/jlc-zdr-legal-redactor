"""Shared Pydantic v2 schemas for ingestion, detection, human-in-the-loop gating, and auditing."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class EntityCategory(str, Enum):
    """Supported sensitive entity and legal privilege categories."""

    SSN = "SSN"
    EIN = "EIN"
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    BANK_ACCOUNT = "BANK_ACCOUNT"
    ROUTING_NUMBER = "ROUTING_NUMBER"
    CREDIT_CARD = "CREDIT_CARD"
    DATE = "DATE"
    STREET_ADDRESS = "STREET_ADDRESS"
    MATTER_ID = "MATTER_ID"
    CLIENT_IDENTITY = "CLIENT_IDENTITY"
    PERSON = "PERSON"
    ORGANIZATION = "ORGANIZATION"
    DEAL_DOLLAR_AMOUNT = "DEAL_DOLLAR_AMOUNT"
    PRIVILEGE_MARKER = "PRIVILEGE_MARKER"
    OCG_EXCEPTION = "OCG_EXCEPTION"
    CONTEXTUAL_SECRET = "CONTEXTUAL_SECRET"


class RiskLevel(str, Enum):
    """Legal and privacy severity classification for a detected span."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class DetectionSource(str, Enum):
    """Origin layer(s) responsible for detecting a sensitive span."""

    DETERMINISTIC = "DETERMINISTIC"
    PRESIDIO = "PRESIDIO"
    LOCAL_LLM = "LOCAL_LLM"
    HYBRID = "HYBRID"


class ReviewStatus(str, Enum):
    """State of a span inside the Mother-May-I approval gate."""

    AUTO_STAGED = "AUTO_STAGED"
    PENDING_REVIEW = "PENDING_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class LineOffset(BaseModel):
    """Exact character and optional PDF bounding box mapping for a single extracted line."""

    page_number: int = Field(..., ge=1, description="1-indexed page number.")
    line_number: int = Field(..., ge=1, description="1-indexed global line number.")
    char_start: int = Field(..., ge=0, description="Inclusive offset into full_text.")
    char_end: int = Field(..., ge=0, description="Exclusive offset into full_text.")
    text: str = Field(..., description="Exact line text matching full_text[char_start:char_end].")
    bbox: tuple[float, float, float, float] | None = Field(
        default=None,
        description="Optional PDF coordinates (x0, y0, x1, y1) for physical redaction.",
    )


class PageSpan(BaseModel):
    """Character span boundaries for an individual document page."""

    page_number: int = Field(..., ge=1)
    char_start: int = Field(..., ge=0)
    char_end: int = Field(..., ge=0)


class IngestedDocument(BaseModel):
    """Normalized document representation preserving exact page, line, and character offsets."""

    document_id: str
    source_path: str
    source_format: Literal["pdf", "docx", "txt"]
    doc_sha256: str
    full_text: str
    page_count: int = Field(..., ge=1)
    pages: list[PageSpan]
    lines: list[LineOffset]
    extractor_used: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DetectedSpan(BaseModel):
    """Single sensitive span emitted by deterministic, Presidio, or local LLM detectors."""

    span_id: str
    category: EntityCategory
    text: str
    start: int = Field(..., ge=0)
    end: int = Field(..., gt=0)
    page: int = Field(..., ge=1)
    line: int = Field(..., ge=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    source: DetectionSource
    risk_level: RiskLevel
    detector_rule: str
    rationale: str


class ReviewQueueItem(BaseModel):
    """A flagged span inside the human-in-the-loop Mother-May-I approval queue."""

    span: DetectedSpan
    context_snippet: str
    status: ReviewStatus
    requires_human_signoff: bool
    gate_reason: str
    replacement_tag: str
    reviewer_id: str | None = None
    reviewer_comment: str | None = None
    decided_at_utc: str | None = None


class ReviewQueue(BaseModel):
    """Structured JSON review queue emitted prior to finalizing document redactions."""

    queue_id: str
    document_id: str
    source_filename: str
    document_sha256: str
    created_at_utc: str
    zdr_strict_mode: bool
    model_fingerprint: dict[str, Any] = Field(default_factory=dict)
    prompt_sha256: str
    items: list[ReviewQueueItem] = Field(default_factory=list)


class ReviewerDecision(BaseModel):
    """Explicit human decision approving or rejecting a flagged span."""

    span_id: str
    action: Literal["approve", "reject"]
    reviewer_id: str = Field(..., min_length=1)
    comment: str = ""
    custom_replacement: str | None = None


class AuditSpanRecord(BaseModel):
    """Privacy-preserving span audit record; hashes raw span text to prevent PII leakage."""

    span_id: str
    category: EntityCategory
    start: int
    end: int
    page: int
    line: int
    confidence: float
    source: DetectionSource
    risk_level: RiskLevel
    status: ReviewStatus
    requires_human_signoff: bool
    replacement_tag: str
    text_sha256: str
    text_length: int
    reviewer_id: str | None = None
    reviewer_comment: str | None = None
    decided_at_utc: str | None = None


class AuditLogEntry(BaseModel):
    """Immutable, hash-chained JSONL audit log entry for zero-trust compliance."""

    audit_id: str
    timestamp_utc: str
    document_id: str
    source_filename: str
    document_sha256: str
    redacted_output_sha256: str
    zdr_strict_mode: bool
    egress_guard_verified: bool
    detector_metadata: dict[str, Any] = Field(default_factory=dict)
    prompt_sha256: str
    span_decisions: list[AuditSpanRecord] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    prev_entry_hash: str
    entry_hash: str


class RedactionResult(BaseModel):
    """Finalized output bundle produced after the Mother-May-I gate passes."""

    document_id: str
    source_filename: str
    redacted_markdown_path: str
    redacted_pdf_path: str | None = None
    review_queue_path: str | None = None
    audit_log_path: str
    audit_entry_hash: str
    redacted_count: int
    rejected_count: int
    redacted_output_sha256: str
