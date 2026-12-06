"""Mother-May-I human-in-the-loop approval gate, physical PDF redaction, and hash-chained audit logging."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf
from pydantic import BaseModel, Field

from src.ingest import compute_file_sha256, extract_context_snippet
from src.models import (
    AuditLogEntry,
    AuditSpanRecord,
    DetectedSpan,
    DetectionSource,
    EntityCategory,
    IngestedDocument,
    RedactionResult,
    ReviewQueue,
    ReviewQueueItem,
    ReviewStatus,
    ReviewerDecision,
    RiskLevel,
)

_RISK_ORDER: dict[RiskLevel, int] = {
    RiskLevel.LOW: 0,
    RiskLevel.MEDIUM: 1,
    RiskLevel.HIGH: 2,
    RiskLevel.CRITICAL: 3,
}

_CONTEXTUAL_PRIORITY_CATEGORIES: set[EntityCategory] = {
    EntityCategory.CLIENT_IDENTITY,
    EntityCategory.DEAL_DOLLAR_AMOUNT,
    EntityCategory.PRIVILEGE_MARKER,
    EntityCategory.OCG_EXCEPTION,
    EntityCategory.CONTEXTUAL_SECRET,
}


class UnapprovedSpansError(RuntimeError):
    """Raised when attempting to finalize redactions while PENDING_REVIEW spans exist."""

    def __init__(self, pending_span_ids: list[str]) -> None:
        self.pending_span_ids = pending_span_ids
        super().__init__(
            f"Mother-May-I gate blocked finalization: {len(pending_span_ids)} span(s) still "
            f"awaiting human sign-off ({', '.join(pending_span_ids[:5])})."
        )


class GatePolicy(BaseModel):
    """Configurable risk policy governing auto-staging vs. mandatory human sign-off."""

    auto_stage_confidence: float = Field(default=0.92, ge=0.0, le=1.0)
    auto_stage_categories: set[EntityCategory] = Field(
        default_factory=lambda: {
            EntityCategory.SSN,
            EntityCategory.EIN,
            EntityCategory.EMAIL,
            EntityCategory.PHONE,
            EntityCategory.BANK_ACCOUNT,
            EntityCategory.ROUTING_NUMBER,
            EntityCategory.CREDIT_CARD,
        }
    )
    always_require_human_categories: set[EntityCategory] = Field(
        default_factory=lambda: {
            EntityCategory.CLIENT_IDENTITY,
            EntityCategory.DEAL_DOLLAR_AMOUNT,
            EntityCategory.PRIVILEGE_MARKER,
            EntityCategory.OCG_EXCEPTION,
            EntityCategory.CONTEXTUAL_SECRET,
            EntityCategory.PERSON,
            EntityCategory.ORGANIZATION,
            EntityCategory.STREET_ADDRESS,
        }
    )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _spans_overlap(a: DetectedSpan, b: DetectedSpan) -> bool:
    return not (a.end <= b.start or a.start >= b.end)


def _pick_winning_span(a: DetectedSpan, b: DetectedSpan) -> DetectedSpan:
    """Merge two overlapping spans cleanly into a single non-overlapping DetectedSpan."""
    _enclosing_legal = {
        EntityCategory.PRIVILEGE_MARKER,
        EntityCategory.OCG_EXCEPTION,
        EntityCategory.CONTEXTUAL_SECRET,
    }
    a_contains_b = a.start <= b.start and a.end >= b.end and (a.end - a.start) > (b.end - b.start)
    b_contains_a = b.start <= a.start and b.end >= a.end and (b.end - b.start) > (a.end - a.start)

    # Prefer enclosing contextual clause over embedded sub-token (e.g., dollar figure inside OCG clause)
    if a_contains_b and a.category in _enclosing_legal:
        primary, secondary = a, b
    elif b_contains_a and b.category in _enclosing_legal:
        primary, secondary = b, a
    else:
        a_ctx = a.category in _CONTEXTUAL_PRIORITY_CATEGORIES
        b_ctx = b.category in _CONTEXTUAL_PRIORITY_CATEGORIES
        if a_ctx and not b_ctx:
            primary, secondary = a, b
        elif b_ctx and not a_ctx:
            primary, secondary = b, a
        elif a.confidence != b.confidence:
            primary, secondary = (a, b) if a.confidence > b.confidence else (b, a)
        elif (a.end - a.start) >= (b.end - b.start):
            primary, secondary = a, b
        else:
            primary, secondary = b, a

    combined_source = primary.source
    if a.source != b.source:
        combined_source = DetectionSource.HYBRID

    higher_risk = (
        primary.risk_level
        if _RISK_ORDER[primary.risk_level] >= _RISK_ORDER[secondary.risk_level]
        else secondary.risk_level
    )
    combined_rule = (
        primary.detector_rule
        if primary.detector_rule == secondary.detector_rule
        else f"{primary.detector_rule}+{secondary.detector_rule}"
    )
    combined_rationale = primary.rationale
    if secondary.rationale and secondary.rationale not in primary.rationale:
        combined_rationale = f"{primary.rationale} | {secondary.rationale}"

    return DetectedSpan(
        span_id=primary.span_id,
        category=primary.category,
        text=primary.text,
        start=primary.start,
        end=primary.end,
        page=primary.page,
        line=primary.line,
        confidence=max(primary.confidence, secondary.confidence),
        source=combined_source,
        risk_level=higher_risk,
        detector_rule=combined_rule,
        rationale=combined_rationale,
    )


def merge_detections(
    det_spans: list[DetectedSpan],
    llm_spans: list[DetectedSpan],
) -> list[DetectedSpan]:
    """Combine Layer 1 and Layer 2 detections, resolving overlaps and promoting HYBRID hits."""
    all_spans = sorted(
        [*det_spans, *llm_spans],
        key=lambda s: (s.start, -(s.end - s.start), -s.confidence),
    )
    if not all_spans:
        return []

    merged: list[DetectedSpan] = []
    for candidate in all_spans:
        overlap_idx: int | None = None
        for idx in range(len(merged) - 1, -1, -1):
            if merged[idx].end <= candidate.start:
                break
            if _spans_overlap(merged[idx], candidate):
                overlap_idx = idx
                break
        if overlap_idx is not None:
            merged[overlap_idx] = _pick_winning_span(merged[overlap_idx], candidate)
        else:
            merged.append(candidate)

    merged.sort(key=lambda s: (s.start, s.end))
    return merged


def _build_redacted_markdown(full_text: str, active_items: list[ReviewQueueItem]) -> str:
    """Replace all approved/auto-staged spans in full_text using exact non-overlapping slices."""
    ordered = sorted(active_items, key=lambda item: item.span.start)
    pieces: list[str] = []
    cursor = 0
    for item in ordered:
        start = item.span.start
        end = item.span.end
        if start < cursor:
            # Defensive guard against partial overlap after custom ordering
            continue
        pieces.append(full_text[cursor:start])
        pieces.append(item.replacement_tag)
        cursor = end
    pieces.append(full_text[cursor:])
    return "".join(pieces)


def apply_pdf_redactions(
    source_pdf_path: Path,
    doc: IngestedDocument,
    active_items: list[ReviewQueueItem],
    output_pdf_path: Path,
) -> Path:
    """Physically scrub approved spans from a PDF text layer using PyMuPDF redaction annotations."""
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(str(source_pdf_path)) as pdf_doc:
        for item in active_items:
            span = item.span
            overlapping_lines = [
                line
                for line in doc.lines
                if not (line.char_end <= span.start or line.char_start >= span.end)
            ]
            matched_pages: set[int] = set()
            labeled = False

            for line in overlapping_lines:
                seg_start = max(span.start, line.char_start)
                seg_end = min(span.end, line.char_end)
                segment = doc.full_text[seg_start:seg_end].strip()
                if not segment:
                    continue
                page_idx = line.page_number - 1
                if not (0 <= page_idx < len(pdf_doc)):
                    continue
                page = pdf_doc[page_idx]
                matched_pages.add(page_idx)

                rects: list[pymupdf.Rect] = []
                if line.bbox is not None:
                    clip = pymupdf.Rect(
                        line.bbox[0] - 3.0,
                        line.bbox[1] - 3.0,
                        line.bbox[2] + 3.0,
                        line.bbox[3] + 3.0,
                    )
                    rects = page.search_for(segment, clip=clip)
                if not rects:
                    rects = page.search_for(segment)

                for rect in rects:
                    page.add_redact_annot(
                        rect,
                        text=item.replacement_tag if not labeled else "",
                        fill=(0.08, 0.08, 0.08),
                        text_color=(1.0, 1.0, 1.0),
                        fontsize=7,
                    )
                    labeled = True

            # Fallback if line offsets did not yield a match
            if not labeled:
                target_page_idx = max(0, min(len(pdf_doc) - 1, span.page - 1))
                page = pdf_doc[target_page_idx]
                matched_pages.add(target_page_idx)
                for rect in page.search_for(span.text.strip()):
                    page.add_redact_annot(
                        rect,
                        text=item.replacement_tag if not labeled else "",
                        fill=(0.08, 0.08, 0.08),
                        text_color=(1.0, 1.0, 1.0),
                        fontsize=7,
                    )
                    labeled = True

        for page in pdf_doc:
            page.apply_redactions()

        pdf_doc.save(str(output_pdf_path), garbage=4, deflate=True)

    return output_pdf_path


def _canonical_entry_payload(entry_dict: dict[str, Any]) -> str:
    payload = {k: v for k, v in entry_dict.items() if k != "entry_hash"}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _compute_entry_hash(prev_entry_hash: str, entry_dict: dict[str, Any]) -> str:
    canonical = _canonical_entry_payload(entry_dict)
    return hashlib.sha256(f"{prev_entry_hash}:{canonical}".encode("utf-8")).hexdigest()


def _read_last_entry_hash(audit_log_path: Path) -> str:
    if not audit_log_path.exists():
        return "GENESIS"
    last_line = ""
    with audit_log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                last_line = line.strip()
    if not last_line:
        return "GENESIS"
    parsed = json.loads(last_line)
    return str(parsed["entry_hash"])


def verify_audit_log_chain(audit_log_path: str | Path) -> tuple[bool, list[str]]:
    """Verify hash-chain continuity and entry hashes across an entire audit_log.jsonl file."""
    path = Path(audit_log_path)
    if not path.exists():
        return False, [f"Audit log file does not exist: {path}"]

    errors: list[str] = []
    expected_prev = "GENESIS"
    entry_count = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            entry_count += 1
            try:
                entry = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {line_num}: Invalid JSON ({exc}).")
                continue

            prev_hash = entry.get("prev_entry_hash")
            if prev_hash != expected_prev:
                errors.append(
                    f"Line {line_num}: Broken chain prev_entry_hash={prev_hash!r}, expected={expected_prev!r}."
                )

            recomputed = _compute_entry_hash(str(prev_hash), entry)
            recorded = entry.get("entry_hash")
            if recorded != recomputed:
                errors.append(
                    f"Line {line_num}: Hash mismatch recorded={recorded!r}, recomputed={recomputed!r}."
                )
            expected_prev = str(recorded)

    if entry_count == 0:
        return False, ["Audit log contains no entries."]
    return len(errors) == 0, errors


class MotherMayIGate:
    """Enforces human-in-the-loop sign-off before generating final redacted documents."""

    def __init__(self, policy: GatePolicy | None = None) -> None:
        self.policy = policy or GatePolicy()

    def _classify_span(self, span: DetectedSpan) -> tuple[ReviewStatus, bool, str]:
        if span.category in self.policy.always_require_human_categories:
            return (
                ReviewStatus.PENDING_REVIEW,
                True,
                f"Category {span.category.value} requires explicit human attorney sign-off.",
            )
        if (
            span.category in self.policy.auto_stage_categories
            and span.confidence >= self.policy.auto_stage_confidence
        ):
            return (
                ReviewStatus.AUTO_STAGED,
                False,
                (
                    f"High-confidence ({span.confidence:.2f} >= "
                    f"{self.policy.auto_stage_confidence:.2f}) deterministic PII auto-staged."
                ),
            )
        return (
            ReviewStatus.PENDING_REVIEW,
            True,
            (
                f"Confidence ({span.confidence:.2f}) or category ({span.category.value}) "
                "below auto-stage threshold; human sign-off required."
            ),
        )

    def stage_for_review(
        self,
        doc: IngestedDocument,
        spans: list[DetectedSpan],
        model_fingerprint: dict[str, Any],
        prompt_sha256: str,
        zdr_strict_mode: bool,
        queue_output_path: str | Path | None = None,
    ) -> ReviewQueue:
        """Build and optionally persist the structured JSON review queue for a document."""
        items: list[ReviewQueueItem] = []
        for span in sorted(spans, key=lambda s: (s.start, s.end)):
            status, requires_signoff, reason = self._classify_span(span)
            items.append(
                ReviewQueueItem(
                    span=span,
                    context_snippet=extract_context_snippet(doc.full_text, span.start, span.end),
                    status=status,
                    requires_human_signoff=requires_signoff,
                    gate_reason=reason,
                    replacement_tag=f"[REDACTED:{span.category.value}]",
                )
            )

        queue_seed = f"{doc.document_id}:{doc.doc_sha256}:{len(items)}"
        queue_id = f"rq_{hashlib.sha256(queue_seed.encode('utf-8')).hexdigest()[:12]}"
        queue = ReviewQueue(
            queue_id=queue_id,
            document_id=doc.document_id,
            source_filename=Path(doc.source_path).name,
            document_sha256=doc.doc_sha256,
            created_at_utc=_utc_now_iso(),
            zdr_strict_mode=zdr_strict_mode,
            model_fingerprint=model_fingerprint,
            prompt_sha256=prompt_sha256,
            items=items,
        )

        if queue_output_path is not None:
            out_path = Path(queue_output_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(queue.model_dump_json(indent=2), encoding="utf-8")

        return queue

    def apply_decisions(
        self,
        queue: ReviewQueue,
        decisions: list[ReviewerDecision],
    ) -> ReviewQueue:
        """Apply explicit reviewer approve/reject decisions to queue items."""
        by_id = {item.span.span_id: item for item in queue.items}
        now_utc = _utc_now_iso()

        for dec in decisions:
            if dec.span_id not in by_id:
                raise KeyError(f"Unknown span_id '{dec.span_id}' in review queue '{queue.queue_id}'.")
            item = by_id[dec.span_id]
            item.status = (
                ReviewStatus.APPROVED if dec.action == "approve" else ReviewStatus.REJECTED
            )
            item.reviewer_id = dec.reviewer_id
            item.reviewer_comment = dec.comment
            item.decided_at_utc = now_utc
            if dec.custom_replacement:
                item.replacement_tag = dec.custom_replacement

        return queue

    def approve_all_pending(
        self,
        queue: ReviewQueue,
        reviewer_id: str = "benchmark_reviewer",
        comment: str = "Batch approved in synthetic benchmark mode.",
    ) -> ReviewQueue:
        """Convenience helper converting all PENDING_REVIEW items into explicit ReviewerDecisions."""
        decisions = [
            ReviewerDecision(
                span_id=item.span.span_id,
                action="approve",
                reviewer_id=reviewer_id,
                comment=comment,
            )
            for item in queue.items
            if item.status == ReviewStatus.PENDING_REVIEW
        ]
        return self.apply_decisions(queue, decisions)

    def finalize(
        self,
        doc: IngestedDocument,
        queue: ReviewQueue,
        output_dir: str | Path,
        audit_log_path: str | Path,
        run_metrics: dict[str, Any] | None = None,
        egress_guard_verified: bool = True,
        save_review_queue: bool = True,
    ) -> RedactionResult:
        """Enforce zero pending items, emit redacted artifacts, and append hash-chained audit entry."""
        pending_ids = [
            item.span.span_id
            for item in queue.items
            if item.status == ReviewStatus.PENDING_REVIEW
        ]
        if pending_ids:
            raise UnapprovedSpansError(pending_ids)

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        audit_path = Path(audit_log_path)
        audit_path.parent.mkdir(parents=True, exist_ok=True)

        active_items = [
            item
            for item in queue.items
            if item.status in {ReviewStatus.AUTO_STAGED, ReviewStatus.APPROVED}
        ]
        rejected_items = [
            item for item in queue.items if item.status == ReviewStatus.REJECTED
        ]

        # 1. Write redacted Markdown
        redacted_md_text = _build_redacted_markdown(doc.full_text, active_items)
        safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(doc.source_path).stem).strip("_") or doc.document_id
        md_path = out_dir / f"{safe_stem}.redacted.md"
        md_path.write_text(redacted_md_text, encoding="utf-8")

        # 2. If source was PDF and exists on disk, physically redact PDF text layer
        pdf_out_path_str: str | None = None
        if doc.source_format == "pdf" and Path(doc.source_path).exists():
            pdf_out_path = out_dir / f"{safe_stem}.redacted.pdf"
            apply_pdf_redactions(Path(doc.source_path), doc, active_items, pdf_out_path)
            pdf_out_path_str = str(pdf_out_path)
            primary_output_sha256 = compute_file_sha256(pdf_out_path)
        else:
            primary_output_sha256 = compute_file_sha256(md_path)

        # 3. Persist updated review queue snapshot if requested
        review_queue_path_str: str | None = None
        if save_review_queue:
            rq_path = out_dir / f"{safe_stem}.review_queue.json"
            rq_path.write_text(queue.model_dump_json(indent=2), encoding="utf-8")
            review_queue_path_str = str(rq_path)

        # 4. Build privacy-preserving audit span records (hashes only, zero raw PII)
        span_records = [
            AuditSpanRecord(
                span_id=item.span.span_id,
                category=item.span.category,
                start=item.span.start,
                end=item.span.end,
                page=item.span.page,
                line=item.span.line,
                confidence=item.span.confidence,
                source=item.span.source,
                risk_level=item.span.risk_level,
                status=item.status,
                requires_human_signoff=item.requires_human_signoff,
                replacement_tag=item.replacement_tag,
                text_sha256=hashlib.sha256(item.span.text.encode("utf-8")).hexdigest(),
                text_length=len(item.span.text),
                reviewer_id=item.reviewer_id,
                reviewer_comment=item.reviewer_comment,
                decided_at_utc=item.decided_at_utc,
            )
            for item in queue.items
        ]

        counts = {
            "total_detected": len(queue.items),
            "auto_staged": sum(1 for i in queue.items if i.status == ReviewStatus.AUTO_STAGED),
            "human_approved": sum(1 for i in queue.items if i.status == ReviewStatus.APPROVED),
            "human_rejected": len(rejected_items),
            "redacted_total": len(active_items),
        }

        prev_hash = _read_last_entry_hash(audit_path)
        timestamp = _utc_now_iso()
        audit_id = f"aud_{hashlib.sha256(f'{doc.doc_sha256}:{timestamp}:{prev_hash}'.encode('utf-8')).hexdigest()[:12]}"

        entry_dict: dict[str, Any] = {
            "audit_id": audit_id,
            "timestamp_utc": timestamp,
            "document_id": doc.document_id,
            "source_filename": queue.source_filename,
            "document_sha256": doc.doc_sha256,
            "redacted_output_sha256": primary_output_sha256,
            "zdr_strict_mode": queue.zdr_strict_mode,
            "egress_guard_verified": egress_guard_verified,
            "detector_metadata": {
                "model_fingerprint": queue.model_fingerprint,
                "redacted_markdown_sha256": compute_file_sha256(md_path),
            },
            "prompt_sha256": queue.prompt_sha256,
            "span_decisions": [r.model_dump(mode="json") for r in span_records],
            "counts": counts,
            "metrics": run_metrics or {},
            "prev_entry_hash": prev_hash,
        }
        entry_hash = _compute_entry_hash(prev_hash, entry_dict)
        entry_dict["entry_hash"] = entry_hash
        audit_entry = AuditLogEntry.model_validate(entry_dict)

        with audit_path.open("a", encoding="utf-8") as handle:
            handle.write(audit_entry.model_dump_json() + "\n")
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                # Some FUSE mounts (e.g., Google Drive in Colab) reject fsync; flush already completed.
                pass

        return RedactionResult(
            document_id=doc.document_id,
            source_filename=queue.source_filename,
            redacted_markdown_path=str(md_path),
            redacted_pdf_path=pdf_out_path_str,
            review_queue_path=review_queue_path_str,
            audit_log_path=str(audit_path),
            audit_entry_hash=entry_hash,
            redacted_count=len(active_items),
            rejected_count=len(rejected_items),
            redacted_output_sha256=primary_output_sha256,
        )
